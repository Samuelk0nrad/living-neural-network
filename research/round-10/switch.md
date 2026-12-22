# Round 10 · How much is it worth changing the command?

[Protocol](protocol.md) · [Research and motivation](../external/when-to-trust-feedback.md) · [Implementation](../../lab/continual/trust/switch.py) · [Tests](../../lab/tests/test_trust_switch.py)

**The classifier had the smallest development cost among these three models.**
It reduced missed reward by 0.58% relative to the existing correction. The
signed value estimate reduced it by 0.19%. Both differences are small enough
to change sign under resampling. This is one pilot with one frozen network.
The [confirmation plan](confirmation.md) keeps signed value as the
primary test of the original question. Classification is a diagnostic.

## What learns

The frozen network already scores every command twice, once from its
original weights and once with a correction fitted to reported rewards.
Call their preferred commands A and B. In separate simulated copies of
the same world, hold each for 160 ms. Subtract the true mean reward
of A from that of B. Call this difference D. Training sees D even if
the signal reported to the learner was noisy. At decision time the
network can only use observations from actions that were actually taken
and its forecasts for the current menu.

| Method | Training target | Loss | Direct evidence from the past |
| --- | --- | --- | --- |
| `switch-value` | D divided by its training root mean square | Mean squared error | Yes |
| `switch-win` | 1 if B wins, 0 if A wins, ½ for ties | Binary cross entropy | Yes |
| `switch-nohistory` | Same as value | Mean squared error | Zeroed |

All three return the entire corrected score vector when their output is
positive and the entire prior vector otherwise. The classification
threshold is a logit of zero. Equal scores within either forecast use
the original first winner. Only the two winners' measured outcomes
contribute to the target, including when the same command wins twice.
The same training function accepts labels measured after replanning.
No mixture can create a third choice in this experiment.

The shared readout takes 46 inputs.

- **33 from completed actions.** Count valid records up to sixteen. For
  reported reward, four reward errors and two motion measurements, take
  the mean, standard deviation and most recent value. For the seven
  recorded channels take the root mean square of changes between
  consecutive valid observations. Compare changes in each of the four
  reward estimates with changes in reported reward using cosine similarity.
  The two estimates on observed sensors retain the old fit. Padding
  contributes nothing. The count reveals how full the window is, so it
  can distinguish cold starts from longer histories.
- **13 from the menu.** Each forecast contributes its mean, spread, best
  score above its mean, and gap to second place. Add the spread of
  differences between forecasts. For each of the two predicted steps
  under each forecast, include the score of B minus that of A. Average
  over ties when computing these four contrasts. The history control
  still receives the corrected forecast, which itself reflects the past.

Standardize using training means and standard deviations and apply the
inverse hyperbolic sine to compress extreme values. Constant inputs use
a scale of one. Two tanh layers of widths 20 and 12 feed a linear output.
There are 1,205 trainable scalars and 93 saved centering, scaling and
reward constants. Removing history leaves 660 first-layer connections
with zero input. The three fits have the same size, initial weights,
examples, and order. The hidden layers use Xavier uniform initialization
from the pair of seeds `[980, 10043]`, with zero biases and a zero output
layer. A separate generator seeded with 980 supplies eight permutations
of all training examples. Each fit makes 1,024 Adam updates at batch
size 256 and learning rate 0.003. Training uses 32-bit arithmetic.
NumPy inference uses 64-bit arithmetic.

## Generated development worlds

Original fit 980 provided 32,768 training decisions and 8,192 development
decisions from separate random streams. At every development decision,
compare the chosen command's true mean reward with the best in the menu.
Lower cost is better. The two forecasts disagreed on 2,529 commands.
The correction helped on 1,799, hurt on 729 and tied on one of those.
These worlds have a different mix of goals and bodies from the earlier
[frozen comparison](../round-9/deployment.md).

| Method | Mean cost | Change from Live | Used B on disagreements | Shuffled cost |
| --- | ---: | ---: | ---: | ---: |
| Prior | 0.0421706 | +0.0132555 | 0 | — |
| Live | 0.0289151 | 0 | 2,529 | — |
| Signed value | 0.0288610 | −0.0000541 | 2,258 | 0.0298927 |
| Win classifier | 0.0287460 | −0.0001691 | 2,194 | 0.0302388 |
| Signed value without direct history | 0.0289211 | +0.0000060 | 2,498 | 0.0290210 |
| Better of A and B in hindsight | 0.0258020 | −0.0031131 | — | — |

**Timing control.** Reassign decisions to use B among examples with
the same layout, physics family, delay, checkpoint and agreement status.
Calculate the exact expected cost by weighting each example's two costs
by the group's choice frequencies. This preserves the number of switches
that can actually affect behavior. Including cases where A and B agree in
the same shuffle would inflate the apparent value of timing. The win
classifier beats its shuffled cost by 4.94%, while using B everywhere
already beats that same shuffle by 4.38%.

**Where the gains came from.** Of 335 disagreements on which the classifier
kept A, this helped 182 times, hurt 152 times and tied once. Hidden goal
reversals and gradual drift together account for 96.7% of the net gain
over Live. The classifier lost ground on one-off false rewards and motor
weakening. The scenario rows below include the whole visit, including
checkpoints before an event. They show gaps in performance that the
overall average can hide.

| Scenario | Choices | Live | Signed value | Win classifier | Without direct history |
| --- | ---: | ---: | ---: | ---: | ---: |
| Centered goal | 1,536 | 0.019662 | 0.019633 | 0.019713 | 0.019656 |
| Shifted goal | 1,536 | 0.029523 | 0.029748 | 0.029603 | 0.029600 |
| One false reward | 1,024 | 0.033750 | 0.033876 | 0.033909 | 0.033880 |
| Reversal | 1,024 | 0.039702 | 0.039402 | 0.038991 | 0.039698 |
| One sensor error | 512 | 0.028244 | 0.028416 | 0.028174 | 0.028191 |
| Persistent sensor shift | 512 | 0.030035 | 0.030168 | 0.029794 | 0.029995 |
| Weakened motor | 512 | 0.020249 | 0.020505 | 0.020585 | 0.020186 |
| Gravity change | 512 | 0.026226 | 0.025928 | 0.025725 | 0.026059 |
| Noisy rewards | 512 | 0.026810 | 0.026537 | 0.026488 | 0.026810 |
| Drifting goal | 512 | 0.036616 | 0.035523 | 0.035422 | 0.036574 |

**Indistinguishable evidence.** The first observation after the event
was captured for 29 pairs of one-off reward errors versus lasting goal
changes and 15 pairs of transient versus lasting sensor offsets.
All three methods produced identical scores and choices within all 44
pairs. At the second through sixth observations after a reward event,
the classifier used different forecasts for the two members in 62 of
162 paired decisions. At those checkpoints their histories and menus
also differed. This does not establish that the classifier recognized
the underlying cause.

**Implementation checks.** I also tested every development choice through
the [shared scoring API](../../lab/continual/trust/scoring.py), first in
a batch and then one at a time. All 24,576 decisions matched. Permuting
the 21 command slots separately for each example with seed 3492 and
putting nonfinite values in the masked padding preserved every score
after reversing the permutations.

**Uncertainty.** Resampling 512 pairs of full generated histories together
with all their checkpoints gives these descriptive 95% ranges for change
from Live. Signed value spans −0.000243 to +0.000135, classification
−0.000367 to +0.000025, and the history control −0.000039 to +0.000057.
These ranges describe variation in this set of worlds. Independent
training seeds and full visits are necessary for the decision in the
[protocol](protocol.md#tests-and-controls).

## Reproduce the pilot

Use the project root and the optional GPU environment with PyTorch 2.13.0
and NumPy 2.5.5. The local environment for this run was
`lab/.cache/r7/env/bin/python`. The [Round 9 training instructions](../round-9/reproduce.md#train-one-pair)
describe how to create one and reproduce the Original file. With the setup
variables defined there, the command for this particular file is
`"$gpu" -m lab.continual.adaptation.study train --cohort replication --cases original --inits 980 --resume`.
The generator ran on CUDA. These three pilot readouts trained on one
CPU thread. Single-decision scoring of the first development example
took about 50 microseconds for each method, measured as the median
of five runs of 1,000 calls excluding the base model and simulation.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
gpu=lab/.cache/r7/env/bin/python
"$gpu" -W error -m unittest lab.tests.test_trust_switch
"$gpu" -W error -m lab.continual.trust.generate --inits 980 --splits train dev --device cuda --resume
"$gpu" -W error - <<'PY'
import numpy as np
from lab.continual.trust import generate, spec, switch

root = spec.CACHE / "pilot"
t = dict(np.load(root / "train.npz"))
d = dict(np.load(root / "dev.npz"))
print(generate.digest(t), generate.digest(d))
h, m, y = (d[k] for k in ("history", "menu", "rewards"))
rows = np.arange(len(h))

def pick(values):
    return np.where(m[:, :, 0] > 0, values, -np.inf).argmax(1)

def cost(choice):
    return y[rows, pick(y)] - y[rows, choice]

a, b = pick(m[:, :, 1:3].mean(2)), pick(m[:, :, 3:5].mean(2))
prior, live = cost(a), cost(b)
print("prior, live, hindsight", prior.mean(), live.mean(), np.minimum(prior, live).mean())
keys = [d[k] for k in ("layout", "family", "delay", "step")]
_, group = np.unique(np.column_stack([*keys, a != b]), axis=0, return_inverse=True)
for case in switch.CASES:
    w = switch.fit(case, t["history"], t["menu"], t["rewards"], seed=980)
    scores = switch.scores(case, w, h, m)
    use = switch.uses_live(case, w, h, m)
    np.testing.assert_array_equal(pick(scores), np.where(use, b, a))
    actual = cost(pick(scores))
    prob = (np.bincount(group, weights=use) / np.bincount(group))[group]
    shuffled = prob * live + (1 - prob) * prior
    print(case, actual.mean(), (use & (a != b)).sum(), shuffled.mean())
    print("better, worse", (actual < live).sum(), (actual > live).sum())
    for kind in np.unique(d["kind"]):
        test = d["kind"] == kind
        print(kind, test.sum(), actual[test].mean())
    delta = np.bincount(d["episode"] // 2, weights=actual - live) / 16
    rng = np.random.default_rng(3492)
    draws = [rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)]
    print("interval", np.quantile(draws, (0.025, 0.975)))
    k = np.isin(d["kind"][::2], ("outlier", "sensor-blip"))
    age = d["step"][::2] - d["event"][::2]
    i = 2 * np.flatnonzero(k & (age == 1))
    np.testing.assert_array_equal(scores[i], scores[i+1])
    j = 2 * np.flatnonzero((d["kind"][::2] == "outlier") & (age >= 2) & (age <= 6))
    print("paired", len(i), len(j), (use[j] != use[j+1]).sum())
PY
```

Training stream digest `ee50dff5f32da0272ce69bda9521f76352189ea7db3b88e1c7029bb50309853f`

Development stream digest `4c4e2d972580c521b93cf6923c4fa53c32568960b02663f65bda314cd71fd28c`
