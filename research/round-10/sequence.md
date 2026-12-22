# Round 10 · Learning how long to trust an observation

[Protocol](protocol.md) · [Temporal estimator](../../lab/continual/trust/sequence.py) · [Tests](../../lab/tests/test_trust_sequence.py) · [Motivation](../external/when-to-trust-feedback.md)

**The first learner nearly always chose the full correction.** A follow-up loss made the network responsive to the order of recent outcomes. It helped shortly after a hidden reversal and hurt after a single false reward. Across the new pilot the existing correction still had lower cost.

## Plan before the pilot

Follow the shared protocol with seed 980 and 32,768 training decisions. Compare three ways to estimate one fraction of the existing reward correction across a whole menu. The main candidate is **sequence-value**. Use **sequence-pool** to test whether the order of the evidence matters and **sequence-error** to test whether the objective matters. Report mean missed reward against the best measured command on the separate development menus. Include the prior, Live and a constant half correction. Inspect costs by scenario only after training.

The hypothesis is that errors persisting for several steps can justify a larger correction than a single surprising outcome. A smaller forecast error may say little about the best command. If the learned rule beats Live but fails against the order-free control, there is no case for attributing the difference to temporal reasoning.

Each method trains the same 493 parameters for eight epochs, batch size 256, Adam learning rate 0.003. The initial weights, data and shuffles match within each pilot. Fourteen scales estimated on training data are fixed. The original controller stays frozen.

## What the shared estimator sees

For each of up to sixteen completed actions, subtract four forecasts from its reported reward. The two estimated rewards use either the predicted movement or the actual next reading, each with and without the correction. The fit precedes the action. Add the movement error and predicted step size. Also include the reported reward and four errors after subtracting their respective averages within the observed window. Neither padding nor future outcomes contribute.

The resulting eleven numbers go through the same linear transformation at every step. Twelve tanh outputs encode the observation and twelve sigmoid outputs control how much it changes each memory channel. Each channel starts with zero state and zero mass. For value `v` and update fraction `r`, use

```
state ← (1 − r) × state + r × v
mass  ← (1 − r) × mass  + r
```

Divide the final state by its mass with a small numerical guard. The implementation uses products of the intervening retention factors to compute this recurrence in parallel. In both `-pool` controls, replace each retention factor with one. Those networks learn a weighted average over observations, insensitive to their explicit order. The underlying movement and reward forecasts can still encode chronology.

Three more numbers describe the menu. Take the standard deviations across commands of the initial scores, corrected scores and differences. All scores average the 80 and 160 ms forecasts. The input channels and these spreads use training root mean square scales and inverse hyperbolic sine compression. A twelve-unit tanh layer combines the memory and spreads into one logit `z`. Its sigmoid `w` gives the fraction of Live used in the score `(1 − w) × prior + w × Live`. It starts at one half. No command gets a separate fraction.

## Training signals

- **Value and pool.** Adding continuous logistic noise to `z` makes the expected cost differentiable. For each command, intersect the intervals on which it beats every rival. If the two forecasts favor opposite sides of a comparison, the crossing is at the log ratio of their absolute score differences. A winning interval from `a` to `b` gets probability `sigmoid(b − z) − sigmoid(a − z)`. Minimize the probability-weighted measured reward gap relative to the best reachable winner. This baseline does not change the gradient. Duplicate lines use the first command. Isolated ties have zero probability in training. Inference uses the unperturbed logit and the first maximum.
- **Error.** Minimize the average squared difference between blended and measured reward over the valid commands in each menu. This gives credit for learning an offset shared by every action.

## Pilot 980

Each pilot uses 8,192 development decisions on fresh simulator draws from the training families. Cost is missed mean reward over 160 ms. Lower is better. The reported training times are one CPU rerun with a single math thread on a shared machine and include the first Torch import.

| Rule | Mean correction fraction | Cost | Changed from Live | Training seconds |
| --- | ---: | ---: | ---: | ---: |
| Prior | 0 | 0.04217059 | — | — |
| Half | 0.5 | 0.03255697 | — | — |
| Live | 1 | 0.02891509 | 0 | — |
| `sequence-value` | 0.99928 | 0.02891394 | 3 | 4.39 |
| `sequence-pool` | 0.99927 | 0.02891394 | 3 | 2.81 |
| `sequence-error` | 0.92341 | 0.02906656 | 260 | 2.42 |

The value model’s fifth and 95th percentiles were 0.99921 and 0.99931. Removing order, reversing the sequence, or reassigning fractions within comparable visits left its average cost unchanged. The error model lowered mean squared forecast error from 0.03214 for the value model to 0.02597, yet picked worse commands on average.

## Follow-up plan after pilot 980

The direct value objective saturated near a full correction on the first pilot. A gradient that vanishes for confident mistakes could prevent the model from leaving that solution. Keep all original methods. On a new pilot with seed 981, add **sequence-margin** and **sequence-margin-pool**. Use the same ordered and order-free networks, data size, and optimization schedule. Change only the training loss. At each boundary where increasing the correction changes the winning command, charge logistic loss for being on the worse side, weighted by the magnitude of the measured reward jump. This gives a large gradient even when a confident choice is wrong.

Check the spread of the learned weights and compare missed reward against both Live and the order-free control. A larger spread alone cannot establish that the model adapted at the right moments. Both pilots are exploratory.

## Pilot 981

| Rule | Mean fraction | Cost | Reassigned | History reversed | Changed from Live | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 0 | 0.04417188 | — | — | — | — |
| Half | 0.5 | 0.03231397 | — | — | — | — |
| Live | 1 | 0.02942100 | — | — | 0 | — |
| `sequence-value` | 0.99928 | 0.02942500 | 0.02942500 | 0.02942500 | 4 | 2.17 |
| `sequence-pool` | 0.99928 | 0.02942500 | 0.02942500 | 0.02942500 | 4 | 1.74 |
| `sequence-error` | 0.93983 | 0.02943052 | 0.02961117 | 0.02977377 | 180 | 1.54 |
| `sequence-margin` | 0.69292 | 0.02975667 | 0.03037713 | 0.03086877 | 800 | 3.29 |
| `sequence-margin-pool` | 0.72444 | 0.02979110 | 0.03039053 | 0.02979110 | 689 | 2.99 |

The margin model’s fifth and 95th percentiles were 0.254 and 0.922. Reassigning its fractions among decisions with the same layout, physics family, delay, checkpoint, visitor and disagreement status increased its cost. The table averages all such assignments, including identity. Conditioning on whether the two forecasts picked different commands keeps fractions associated with actual opportunities to change the decision. Reversing the records also increased cost. Both checks can disrupt correlations with the current menu. The separately trained order-free control is the more direct test of the value of order. Its cost was only 0.00003443 higher.

**What happened after a surprise?** All models gave identical fractions to paired worlds while observations matched. This covered 713 paired checkpoints on pilot 980 and 689 on pilot 981, including 44 per pilot immediately after the first surprising report. Here are the next two through five completed reports counted from the event in pilot 981. The initial surprising report is number one.

| Event | Decisions | Margin fraction | Margin cost | Live cost |
| --- | ---: | ---: | ---: | ---: |
| Single false reward | 145 | 0.495 | 0.045021 | 0.040013 |
| Lasting reversal | 145 | 0.407 | 0.050757 | 0.054904 |
| Single sensor error | 68 | 0.643 | 0.042271 | 0.042030 |
| Persistent sensor shift | 68 | 0.687 | 0.050668 | 0.049999 |

An initially counterintuitive result was that less trust in Live helped after the reversal. Its regression still includes reports from the old goal, so blindly increasing its influence could amplify stale feedback. The pilots establish no cause for that difference. These overlapping decisions come from one model per pilot on fixed paths. The [confirmation plan](confirmation.md) sets separate requirements for new fits and full visits.

## What no amount of training can distinguish from the first report

This additional diagnostic uses the paired checkpoints immediately after a single surprising reward. One world reverses the goal and the other reports a false reward that looks exactly like that reversal. The observations, forecasts and proposals still match. Any controller using only this evidence must make the same choice, or the same distribution of choices, in both worlds.

Take the mean of the two best rewards when allowed to choose separately. Subtract the best mean reward when forced to take one command in both. Even a hypothetical evaluator that knows both payoff tables but cannot tell the worlds apart has to lose at least this much on average. The two members of each pair count equally.

| Pilot | Pairs without a shared best command | Minimum missed reward | Live | Minimum as a fraction of Live |
| --- | ---: | ---: | ---: | ---: |
| 980 | 26 of 29 | 0.035266 | 0.061028 | 57.8% |
| 981 | 31 of 32 | 0.037636 | 0.053271 | 70.7% |

This lower bound applies only to these deliberately ambiguous menus with one command held for 160 ms. A policy can gain new evidence when it is allowed to replan. The corresponding bounds for the 15 and 12 paired sensor disturbances were zero. There the true reward was unchanged by the disturbance over the two simulated steps.

## Reproduction

Use the optional Torch environment and cached replication models described in [Round 9](../round-9/reproduce.md). From the repository root, set `py` to the interpreter in that environment. Data generation uses CUDA and the sequence pilot uses one CPU thread. The tests also run in the default CPU environment and skip two training checks there.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
"$py" -W error -m unittest lab.tests.test_trust_sequence
"$py" -W error -m lab.continual.trust.generate --inits 980 981 --splits train dev --resume
sed -n '/^```python$/,/^```$/p' research/round-10/sequence.md | sed '1d;$d' | "$py" -W error -
```

The train and development digest prefixes for seed 980 were `ee50dff5` and `4c4e2d97`. For seed 981 they were `1dd783dc` and `a9186a39`. An early follow-up command changed the optimizer seed while still loading 980. The digest check caught this mismatch. The 981 results above use regenerated fits with the correct 981 streams. A second fit reproduced the reported costs.

On the first 2,048 development menus of pilot 981, individual NumPy calls to `scores` reproduced the batched scores exactly for all five methods. Median time per call ranged from 84 to 105 microseconds across methods, measured in eight blocks of 256 calls on the shared CPU. This excludes the frozen network's forecasts and simulator time.

<details>
<summary>Run both pilot comparisons</summary>

```python
import json
from time import perf_counter

import numpy as np
from lab.continual.trust import generate, scoring, sequence


def load(seed, split):
    path = generate.folder(seed) / f"{split}.npz"
    record = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as arrays:
        data = dict(arrays)
    assert record["settings"]["init"] == seed
    assert record["settings"]["split"] == split
    assert generate.digest(data) == record["sha256"]
    return data


for seed in (980, 981):
    print(seed)
    train, dev = load(seed, "train"), load(seed, "dev")
    h, m, y = (dev[k] for k in ("history", "menu", "rewards"))
    p, c = scoring.endpoints(m)
    valid = m[..., 0] > 0
    best = np.where(valid, y, -np.inf).max(1)
    first, last = scoring.choose(m, p), scoring.choose(m, c)
    since = dev["step"] - dev["event"]
    paired = np.isin(dev["kind"][::2], ("outlier", "sensor-blip")) & (since[::2] <= 1)
    print("Paired checks", paired.sum(), (paired & (since[::2] == 1)).sum())

    def cost(a):
        s = (1 - a[:, None]) * p + a[:, None] * c
        return best - y[np.arange(len(y)), scoring.choose(m, s)]

    for event in ("outlier", "sensor-blip"):
        i = np.flatnonzero((dev["kind"] == event) & (since == 1))
        np.testing.assert_array_equal(h[i], h[i + 1])
        np.testing.assert_array_equal(m[i], m[i + 1])
        common = np.where(valid[i], (y[i] + y[i + 1]) / 2, -np.inf)
        alone = (best[i] + best[i + 1]) / 2
        bound = alone - common.max(1)
        live = alone - common[np.arange(len(i)), last[i]]
        print(event, len(i), (bound > 0).sum(), bound.mean(), live.mean())

    def shuffled(a):
        keys = [dev[k] for k in ("layout", "family", "visitor", "delay", "step")]
        group = np.unique(np.stack([*keys, first != last], 1), axis=0, return_inverse=True)[1]
        loss = np.zeros(len(y))
        for g in np.unique(group):
            i = np.flatnonzero(group == g)
            # All within-group pairings, including the original assignments.
            z = (1 - a[i, None]) * p[i, None] + a[i, None] * c[i, None]
            j = np.where(valid[i, None], z, -np.inf).argmax(2)
            loss[i] = best[i] - y[i[:, None], j].mean(1)
        return loss.mean()

    for label, alpha in (("prior", 0), ("Live", 1), ("half", 0.5)):
        print(label, cost(np.full(len(y), alpha)).mean())

    methods = sequence.CASES if seed == 981 else sequence.CASES[:3]
    for method in methods:
        start = perf_counter()
        args = (train[k] for k in ("history", "menu", "rewards"))
        w = sequence.fit(method, *args, seed=seed, device="cpu")
        duration = perf_counter() - start
        a = sequence.weight(method, w, h, m)
        np.testing.assert_array_equal(a[::2][paired], a[1::2][paired])
        z = sequence.scores(method, w, h, m)
        np.testing.assert_array_equal(z, (1 - a[:, None]) * p + a[:, None] * c)
        rev = sequence.weight(method, w, h[:, ::-1], m)
        mse = (((z - y)**2 * valid).sum(1) / valid.sum(1)).mean()
        print(method, duration, "seconds")
        print("Mean and percentiles", a.mean(), np.percentile(a, [5, 50, 95]))
        print("Missed, shuffled, reversed, MSE", cost(a).mean(), shuffled(a), cost(rev).mean(), mse)
        print("Different from Live", (scoring.choose(m, z) != last).sum())
        if method == "sequence-margin":
            for event in ("outlier", "reversal", "sensor-blip", "sensor-shift"):
                i = (dev["kind"] == event) & (since >= 2) & (since <= 5)
                print(event, i.sum(), a[i].mean(), cost(a)[i].mean(), cost(np.ones(len(y)))[i].mean())
```

</details>
