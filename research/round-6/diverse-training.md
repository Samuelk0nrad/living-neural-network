# Do more varied worlds and reachable training goals improve control?

**The strongest result across both familiar and changing goals came from
training with more sensors and targets taken from the training trajectories
themselves.** This recipe, `future-wide`, used the `slope` correction to
adjust how strongly the last eight rewards affect the next decision. It
gained 0.21604 over the previous default on the seven simulated bodies,
winning 68 of 84 matched visits. Its advantage on the two-joint arm and
quadcopter was small. Neither drone demonstrated reliable flight.

Focusing only on the seven bodies would pick a different recipe. With the
same reward correction, training exclusively on goals visible in the readings
scored highest there but lost ground when a hidden goal changed.

These are [development results](protocol.md#development). We tried 24 variants
on training seed 330 and extended ten of them to 331 and 332. We used those
results to guide the search. An independent comparison must decide whether to
promote a model. No evaluation trajectory was used to generate training data.

## Separate training from the reward correction

The [two-step loss](../round-5/center-path.md) starts at one real observation.
The network predicts the first change from the first command, then predicts
the next change using the first prediction as its latest observation of
movement. Both endpoint errors train the same 4,058 weights. The second action
comes from the recorded training sequence. At evaluation the planner tests
each of 25 commands held for two steps and executes only the first step.

During use the network estimates the reward of a possible next state. It
adjusts this estimate to fit the last eight real rewards. Raising the ridge
penalty from 0.01 to 1.0 makes this temporary correction more conservative. We
measured both settings on exactly the same learned weights. The stronger
penalty can be costly on a new objective where past feedback matters more than
a pretrained preference.

- The original two-step model had mean reward −0.27096 at penalty 0.01 and
  −0.06854 at penalty 1.0. That change alone gained **0.20242**.
- The best recipe at penalty 1.0, `future-view-wide`, scored −0.22745 and
  −0.02521 at the same two penalties. At penalty 1.0 it gained **0.04332**
  over the standard two-step model and won 56 of 84 visits. The three gains
  averaged within training seed were +0.04300, +0.06471 and +0.02226.
- Against the centered default it gained 0.25004 overall and won 66 of
  84 visits.
  The first two training seeds gained 0.04262 and 0.00753 on the two-joint
  arm. The third lost 0.16575. The near-zero average difference on the
  quadcopter includes just four wins in twelve trials.

| Body | Centered default | Two steps, penalty 1 | `future-view-wide`, penalty 1 | Change vs default | Visits won | Fits improved |
|---|---:|---:|---:|---:|---:|---:|
| Sliding arm | −0.26594 | +0.49745 | +0.58054 | +0.84648 | 12/12 | 3/3 |
| Two-joint arm | −0.06790 | −0.19194 | −0.10643 | −0.03854 | 6/12 | 2/3 |
| Planar drone | −0.88228 | −0.85791 | −0.85787 | +0.02441 | 10/12 | 3/3 |
| Cart and pole | −0.44622 | −0.30015 | −0.23632 | +0.20990 | 12/12 | 3/3 |
| Tracker | +0.14098 | +0.54030 | +0.54437 | +0.40339 | 12/12 | 3/3 |
| Quadcopter | −0.52721 | −0.56566 | −0.52701 | +0.00020 | 4/12 | 2/3 |
| Rover | +0.12181 | +0.39815 | +0.42623 | +0.30441 | 10/12 | 3/3 |

The combined model had 159 planar crashes, 145 cart falls and 125 quad crashes
over 12 visits per body. The previous default had 162, 173 and 132. A
reduction in failures can coexist with poor control.

## How we generated the different experiences

Every fit uses 4,096 episodes of 32 transitions, eight passes, 64 pairs per
batch and 8,192 updates. It keeps the original eight-sample memory, reward
head and motion predictor. The controller receives anonymous signals, commands
and reward. It has no body identifier or special controller for a difficult
task.

The [standard worlds](../round-5/worlds.md) move, rotate, collide and stretch
springs. World parameters vary by episode. We test wider variations because
simulated dynamics can support transfer, while the parameter distribution can
affect performance. See [Peng et al.](https://arxiv.org/abs/1710.06537) and
[DORAEMON](https://proceedings.iclr.cc/paper_files/paper/2024/hash/56adf9cb91aedfa41ce24398782a012f-Abstract-Conference.html).
These trials test simulation transfer only.

### Observations and mechanics

- `wide` changes the sensor and motor counts from (1,1), (2,2), (4,3), (6,2)
  to (5,1), (2,2), (4,3), (8,2). With a single reading the relative sensor
  weight always equals one. Multiple readings give that part of the network a
  training signal. The wider layouts require more computation per batch. A
  `-wide` suffix denotes these counts throughout this screen.
- `units` multiplies each extra reading by a fixed factor drawn log-uniformly
  from one third to three. `curved` adds a random phase and takes the sine
  after this scaling. Neither change alters the goal readings or rewards.
- `velocity`, `inertia`, `unstable` and `mixed` use wider layouts and replace
  half the episodes of each layout with a driven point mass. Its motor
  directions rotate with position. The regimes use strong damping, a restoring
  force, an outward force, or a uniform mixture, respectively. All have a
  partially elastic boundary. Additional readings include speed and sine or
  cosine of position. We recompute the shifted rewards from the new motion
  before constructing history. The
  [generator](../../lab/continual/diverse_training.py) specifies all
  coefficients.

### Goals

Most reference trajectories use a hidden shift in the reward optimum. Only
about a third use a zero shift. We varied this distribution separately from
the mechanics.

- `origin` uses each world's original visible displacement and reward,
  removing hidden shifts from all training episodes.
- `future` draws a uniformly random endpoint among the 32 reached states in
  half the training episodes per layout. It subtracts this endpoint's goal
  coordinates from every observation of the episode and recomputes all rewards
  and reward histories. This shifts the target without changing the physical
  displacements. The endpoint can occur before or after a particular training
  command. No evaluation endpoint is used. This draws on the goal relabeling
  idea in
  [Hindsight Experience Replay](https://proceedings.neurips.cc/paper_files/paper/2017/hash/453fadbd8a1a3af50a9df4df899537b5-Abstract.html).
  Here it replaces a subset of training examples in a supervised forecasting
  loss, with no extra replay updates.
- `future-all` uses reached endpoints on every episode. `future-medium` and
  `future-strong` use the half-replaced recipe with penalty 0.1 and 1.0 during
  training, respectively. All other variants train with penalty 0.01.
- `future-view` first maps the selected goal coordinates into a smooth random
  view using six sinusoidal features with random phases and two linear maps.
  The view stays fixed throughout the episode. It subtracts the reached
  endpoint in this space. Physical commands and auxiliary readings stay the
  same. Motion labels for the changed readings and reward histories are
  regenerated.
- `moving` shifts the goal sinusoidally in half the episodes. Each axis uses
  amplitude 0.3 and an independent frequency of 0.3–3 radians per second.

The reached-goal variants change both goal distances and the fraction of
unshifted labels. We cannot assign the entire gain to reaching the target. At
penalty 1.0 the simpler `origin` came within 0.00643 of `future-view-wide`.
The latter won 45 of 84 pairs and two of three fit means in this comparison.
Against `future-wide` the gain was 0.02791 and against `future-view` it was
0.02643.

### Command history

We altered the generated command stream and ran the resulting commands through
the simulator again. All four variants then used the same goal relabeling as
`future`. In `held` the second command of every pair repeats the first. In
`bursts` each command after the first repeats its predecessor with probability
0.5. In `quiet` the whole command is zero with probability 0.33. In `extreme`
we transform each original motor value with `tanh(2.5 × value)`.

## Results across three development fits

Each training seed contributes four 20-second visits per body. We average all
seven body means equally in their native reward units. This aggregation is a
choice. A given reward difference can matter more on one body than another.
Each visit uses the same matched wiring, start, exploration draws and
proposals across methods. All trials include time spent down after a crash.
The table gives absolute mean rewards. Counts use the stronger penalty and
compare against the original centered model with its usual penalty 0.01.

| Training recipe | Penalty 0.01 | Penalty 1.0 | Wins vs default | Planar crashes / cart falls / quad crashes |
|---|---:|---:|---:|---:|
| Original centered | −0.27525 | −0.07863 | 66/84 | 153 / 149 / 129 |
| One step, trained in pairs | −0.25449 | −0.08558 | 62/84 | 153 / 152 / 128 |
| Two steps, original data | −0.27096 | −0.06854 | 63/84 | 155 / 152 / 130 |
| `unstable` | −0.29476 | −0.09749 | 65/84 | 151 / 138 / 122 |
| `future` | −0.21108 | −0.03739 | 66/84 | 155 / 145 / 127 |
| `future-wide` | −0.24007 | −0.05313 | 63/84 | 155 / 139 / 130 |
| `moving` | −0.22457 | −0.05318 | 65/84 | 154 / 154 / 128 |
| `future-medium` | −0.22212 | −0.04851 | 65/84 | 156 / 142 / 125 |
| `future-all` | −0.20415 | −0.05933 | 63/84 | 153 / 140 / 126 |
| `bursts` | −0.20890 | −0.07307 | 63/84 | 151 / 151 / 126 |
| `origin` | −0.22580 | −0.03165 | 66/84 | 155 / 139 / 126 |
| `future-view` | −0.22296 | −0.05165 | 61/84 | 151 / 149 / 128 |
| `future-view-wide` | −0.22745 | −0.02521 | 66/84 | 159 / 145 / 125 |

The [selection runner](../../lab/continual/selection.py) uses the name `wide`
for `future-wide` and `projected` for `future-view-wide`. Here the pilot `wide`
is the count change alone.

## What happens when the reward changes?

We reused four sets of trained weights with three ways of adjusting the
reward forecast. In [the calibration code](../../lab/continual/context_learning.py),
`ridge` fixes the penalty at 1.0. Both slope variants start at penalty 0.01.
They reduce the local correction when the forecast from pretraining already
agrees with recent rewards. The `slope` variant uses half of the measured
slope and `full-slope` uses all of it. Neither changes the stored weights.

Each row combines the same 84 whole visits as above with 48 additional test
cases per feedback condition. These use four synthetic world families, five
sensor wires, three motors and the same 12 development seeds. Each feedback
score averages only the final 100 decisions.

- Center and ring give the actual scores when asked to reach the center or a
  radius of 0.6. In the paired ring test, the only intervention is which
  reward is returned. Ring response is the ring score with ring feedback
  minus the ring score of the trajectory produced with center feedback.
- Reversal changes a hidden target to its opposite after 100 decisions. In
  the rescaled version each permuted sensor also gets its own fixed unit
  multiplier sampled log-uniformly between 0.25 and 4.

| Training | Correction | Native mean | Center | Ring | Ring response | Reversal | Rescaled |
|---|---|---:|---:|---:|---:|---:|---:|
| `centered` | original | −0.27525 | +0.55238 | +0.31259 | +0.35235 | +0.22323 | −0.01336 |
| `path` | ridge | −0.06854 | +0.53041 | +0.14806 | +0.13877 | +0.03583 | −0.04973 |
| `path` | slope | −0.10612 | +0.62980 | +0.35259 | +0.44082 | +0.23155 | −0.00723 |
| `path` | full-slope | −0.10017 | +0.60305 | +0.34582 | +0.41122 | +0.21969 | −0.02063 |
| `origin` | ridge | −0.03165 | +0.57258 | +0.07610 | +0.10091 | −0.02367 | −0.04698 |
| `origin` | slope | −0.01824 | +0.64940 | +0.22704 | +0.38989 | +0.12486 | +0.02449 |
| `origin` | full-slope | −0.03459 | +0.63734 | +0.26274 | +0.37615 | +0.09125 | −0.03078 |
| `future` | ridge | −0.03739 | +0.55873 | +0.10947 | +0.16457 | −0.02588 | −0.05685 |
| `future` | slope | −0.06238 | +0.63989 | +0.30220 | +0.44774 | +0.17753 | −0.01450 |
| `future` | full-slope | −0.03645 | +0.63397 | +0.28611 | +0.40784 | +0.07145 | −0.03347 |
| `future-wide` | ridge | −0.05313 | +0.53554 | +0.12268 | +0.14138 | +0.00565 | −0.07409 |
| `future-wide` | slope | −0.05921 | +0.66424 | +0.34849 | +0.48520 | +0.25110 | +0.03908 |
| `future-wide` | full-slope | −0.05280 | +0.65661 | +0.31151 | +0.44669 | +0.17154 | −0.01877 |
| `future-view-wide` | ridge | −0.02521 | +0.51620 | +0.06326 | +0.10771 | −0.01428 | −0.09295 |
| `future-view-wide` | slope | −0.04841 | +0.63490 | +0.31993 | +0.43526 | +0.14507 | +0.01430 |
| `future-view-wide` | full-slope | −0.03095 | +0.60539 | +0.29152 | +0.36480 | +0.10216 | −0.09003 |

Of the twelve combinations of changed data and correction, only `future-wide`
with `slope` exceeded the centered default in every column. To isolate the
effect of training data, compare this with `path` using the same `slope`
correction. The mean gain on the seven bodies was 0.04690, with 58 of 84
visits won and all three training seeds ahead. Reversal improved 0.01955,
while the ring score fell 0.00410. The reference `path` model still did
slightly better on the planar drone and rover.

| Body | Standard data, slope | `future-wide`, slope | Change vs centered default | Wins vs default | Fits improved |
|---|---:|---:|---:|---:|---:|
| Sliding arm | +0.31696 | +0.43380 | +0.69974 | 12/12 | 3/3 |
| Two-joint arm | −0.06628 | −0.06473 | +0.00317 | 8/12 | 2/3 |
| Planar drone | −0.85939 | −0.86187 | +0.02041 | 9/12 | 3/3 |
| Cart and pole | −0.38892 | −0.27851 | +0.16772 | 11/12 | 3/3 |
| Tracker | +0.44481 | +0.54270 | +0.40171 | 12/12 | 3/3 |
| Quadcopter | −0.53128 | −0.52262 | +0.00459 | 5/12 | 2/3 |
| Rover | +0.34129 | +0.33675 | +0.21494 | 11/12 | 3/3 |

The new model still had 158 planar crashes, 149 cart falls and 126 quad
crashes. The quadcopter score beat the default on only five of twelve visits.

Against the centered default, the gain on reversal was 0.02787, with wins on
25 of 48 trials. It improved
on three families and lost 0.10112 on the lattice. Under rescaling its mean
reward was barely positive. The average ring score improved on two of three
training seeds. This is a reason to compare the recipe on independent seeds,
with no guarantee that the small gains will persist.

## All pilot results

Every row below uses only training seed 330 and four visits per body. Both
reward columns show the difference from the original centered controller with
penalty 0.01. The wins use penalty 1.0. Extensions were chosen during
development to check promising results and isolate related controls.

| Pilot | Change at 0.01 | Change at 1.0 | Wins | Extended |
|---|---:|---:|---:|---|
| `wide` | −0.00388 | +0.13050 | 21/28 | No |
| `units` | −0.02668 | +0.20077 | 22/28 | No |
| `curved` | −0.02879 | +0.19396 | 23/28 | No |
| `curved-wide` | −0.06869 | +0.12385 | 22/28 | No |
| `velocity` | −0.07916 | −0.02472 | 18/28 | No |
| `inertia` | −0.05436 | +0.11428 | 22/28 | No |
| `unstable` | +0.00441 | +0.19529 | 24/28 | Yes |
| `mixed` | −0.04060 | +0.08099 | 19/28 | No |
| `future` | +0.04176 | +0.25307 | 24/28 | Yes |
| `future-wide` | +0.03545 | +0.22268 | 23/28 | Yes |
| `moving` | +0.02185 | +0.23552 | 22/28 | Yes |
| `moving-wide` | −0.00848 | +0.19743 | 24/28 | No |
| `future-strong` | +0.02178 | +0.25224 | 23/28 | No |
| `future-medium` | +0.05313 | +0.26406 | 24/28 | Yes |
| `future-all` | +0.06304 | +0.24832 | 24/28 | Yes |
| `future-all-wide` | +0.03563 | +0.23209 | 21/28 | No |
| `origin` | +0.05254 | +0.25496 | 23/28 | Yes |
| `origin-wide` | +0.02454 | +0.23366 | 21/28 | No |
| `future-view` | +0.06638 | +0.24747 | 22/28 | Yes |
| `future-view-wide` | +0.05519 | +0.27324 | 23/28 | Yes |
| `held` | +0.07204 | +0.17498 | 24/28 | No |
| `bursts` | +0.08350 | +0.23296 | 23/28 | Yes |
| `quiet` | +0.07621 | +0.23721 | 22/28 | No |
| `extreme` | +0.04108 | +0.19850 | 22/28 | No |

## Reproduce

From the repository root, run the following for the three main data variants.
The full command repeats all 44 fits and both inference settings. The training
scripts write numeric weights and complete visit records under
`lab/.cache/r6/diverse/`. The `_p1` suffix denotes penalty 1.0 at inference.
Numeric checkpoints only store the original model weights, so set the penalty
again after loading. The reference screen supplies ordinary centered, one-step
and two-step fits. To get the stronger-penalty comparison, load the
corresponding numeric checkpoint with `demo.load(path, centered=True)`, set
`model.penalty = 1.0` and run `screen.evaluate(model, init)` with its original
training seed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m unittest lab.tests.test_diverse_training
uv run --locked -m lab.continual.screen --jobs 4 --output lab/.cache/r6/references.json
uv run --locked -m lab.continual.diverse_training --jobs 4 --output lab/.cache/r6/diverse/main.json
uv run --locked -m lab.continual.diverse_training --full --jobs 4 --output lab/.cache/r6/diverse/all.json
```

Retraining `future`, `future-wide` and `future-view-wide` on all three seeds
reproduced all nine numeric weight files and the 18 visit logs byte for byte.
The [tests](../../lab/tests/test_diverse_training.py) independently replay
changed commands and reconstruct relabeled histories. When an experiment
appends alternative command outcomes to an episode, it can supply the original
trajectory length to keep these extra outcomes out of the goal draw. Every
branch still receives the same transformed goal as the original trajectory.

To reproduce the last comparison, run the full command above and then the
following from the repository root. The [calibration study](../../lab/continual/context_learning.py)
supplies the matching centered and two-step reference rows.

```python
from itertools import product

import numpy as np

from lab.continual import context_learning, demo, ring, screen

sources = ("origin", "future", "future-wide", "future-view-wide")
for source, rule in product(sources, ("ridge", "slope", "full-slope")):
    native, goals = [], []
    for init in screen.INITS:
        path = screen.ROOT / "diverse" / f"{source}-{init}.npz"
        model = context_learning.calibrate(demo.load(path, centered=True), rule)
        native.extend(row["mean"] for row in screen.evaluate(model, init))
        for family, seed in product(ring.FAMILIES, screen.seeds(init)):
            trial = context_learning.goals(model, family, seed)
            trial["response"] = trial["ring"] - trial["cross"]
            goals.append(trial)
    fields = ("center", "ring", "response", "reversal", "rescaled")
    scores = [np.mean([trial[field] for trial in goals]) for field in fields]
    print(source, rule, np.mean(native), *scores)
```
