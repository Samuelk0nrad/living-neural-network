# Round 10 · Do actions need different amounts of feedback?

[Study protocol](protocol.md) · [Confirmation plan](confirmation.md) · [Implementation](../../lab/continual/trust/relative.py) · [Tests](../../lab/tests/test_trust_relative.py)

**The clearest pilot gain came from letting the model amplify or reverse a correction.** This follow-up reduced missed reward by 2.34% on fit 981. The original per-command blend improved by 0.78% on fit 980 and slipped behind Live on fit 981. The follow-up also made worse choices after isolated bad feedback. These are exploratory decisions on the training simulator families. A complete visit and a new fit can behave differently.

## What changes in the model

The motion forecast, initial reward prediction and live correction are frozen. During post-training the same 801 additional weights learn to combine the reward forecasts for all bodies and commands. The scorer sees only the following evidence.

- Up to sixteen completed observations. Each contains the reported reward, four forecast errors, the motion error and the predicted movement size. Both one-step reward predictions were recorded before the outcome. The other two errors use the same old reward fit at the sensor values actually observed. Summarize each channel by its mean, standard deviation and most recent value.
- Four scores per candidate. These are the prior and corrected predictions at 80 ms and 160 ms. Subtract the average over the valid commands separately for each forecast and horizon. Record each log spread and the two correlations between the forecasts, then give each candidate its own four standardized scores.

This gives 27 shared inputs, standardized with 54 fixed training statistics, and four inputs per command. Invalid entries contribute nothing. A zero history gives zero history features before standardization. The minimum scale for a divisor or logarithm is 0.000001. No observed simulator identity, true target, change label, command index or unchosen outcome goes into the scorer.

A 16-unit tanh layer processes shared evidence. A second 16-unit tanh layer combines this with each command's four features. One linear readout gives a logit per command. The common-weight control averages these logits across the valid commands before applying a sigmoid. The per-command treatment applies the sigmoid to each logit directly. Each score is the centered two-step prior plus that fraction of the centered change after live correction.

With a common fraction this preserves the ranking of the corresponding blend of raw forecasts. With different fractions, adding a constant to all actions in just one forecast could otherwise change the winner. Centering first prevents that problem. The [constructed example](../../lab/tests/test_trust_relative.py) shows a command that loses for every common fraction and can win with different fractions.

## Matched objectives

| How training errors are charged | One fraction | One per command |
| --- | --- | --- |
| Mean squared error over all pairwise reward differences | `relative-shared` | `relative-action` |
| Loss on pair order weighted by measured reward differences | `relative-regret-shared` | `relative-regret` |

For the first loss, subtract the mean prediction error within the menu and multiply its mean square by `2n/(n−1)` for `n` valid commands. This equals the mean squared error over unordered pairs. For the second, put the higher-reward command first and charge `reward difference × softplus((lower score − higher score) / unit)`. The unit is the root mean square of the centered prior and corrected two-step means together. Tied outcomes have zero weight for this loss. The name “regret” refers to the cost-weighted ranking objective. It is a surrogate for the reward missed by the highest scoring command.

The two squared-error variants and the per-command ranking variant were specified before examining development results. I added `relative-regret-shared` after that pilot to isolate the effect of conditioning on the individual action under the same ranking loss. In both comparisons the initialization, optimizer, inputs and shuffles match. Use eight passes over 32,768 menus, 256 decisions per batch, and Adam at 0.003. Fit in 32-bit precision on one CPU thread and evaluate using 64-bit NumPy. Both ranking methods require a comparison for every pair. The squared loss computes the equivalent sum over commands in linear time.

## Development results on fit 980

A separate 8,192 decisions include 512 matched episode pairs, eight checkpoints each, across four simulated families and four layouts. The displayed cost is mean missed reward against the best measured command in that menu over 160 ms. Smaller is better. Trust is the mean correction fraction over all valid commands. The development grid of 101 constant fractions in increments of one percentage point favored the full correction.

| Scoring rule | Cost | Best or tied | Mean trust | Cost after history shuffle |
| --- | ---: | ---: | ---: | ---: |
| Initial prior | 0.042171 | 30.73% | 0% | — |
| Live | 0.028915 | 38.45% | 100% | — |
| Common fraction, squared error | 0.028949 | 38.40% | 93.69% | 0.029187 |
| Per command, squared error | 0.028924 | 38.44% | 93.69% | 0.029180 |
| Common fraction, ranking | 0.028876 | 38.26% | 91.70% | 0.029540 |
| Per command, ranking | 0.028690 | 38.32% | 92.55% | 0.029405 |

The shuffle reassigns only the history, keeping the current menu fixed. The table averages ten permutations within the same family, layout, delay, checkpoint and visitor strategy. This tests whether the history matches the current decision. It can also create inconsistent combinations of history and forecast, so it cannot establish that the model detected a particular kind of change.

The per-command ranking method improved 187 choices and worsened 166 relative to Live. The other 7,839 had the same measured reward. Its 0.78% lower mean cost came with a slightly smaller fraction of best commands. Resampling whole episode pairs 10,000 times gave a descriptive interval from −0.000515 to +0.000057 around its mean cost change of −0.000225 versus Live. Against the common ranking control the change was −0.000186 with interval −0.000399 to +0.000011. These intervals condition on one fitted model and omit training variability.

### Did the extra flexibility help?

The per-command ranking model selected a command preferred by neither endpoint on 210 of 8,192 decisions. Only 33 selections were impossible for **every** common blend of the same two forecasts. The squared-error version made 85 such intermediate choices, 11 unreachable. Both common-fraction controls made zero unreachable choices. The check intersects the exact rational intervals on which the selected command outranks each rival, assigning ties to the earlier index.

Averaging the trained ranking model's logits at inference raised cost from 0.028690 to 0.028753. On the 33 unreachable choices, the per-command version increased pooled cost by 0.000018 relative to averaging, with the whole development set as denominator. The small gain came from other decisions. The ability to reach extra commands gave no evidence of a benefit on its own.

### Did it adapt to the right events?

These rows include only choices after the first event observation. The learner did not receive these labels.

| Change | Choices | Live | Per-command ranking |
| --- | ---: | ---: | ---: |
| Gradually drifting goal | 290 | 0.040174 | 0.035296 |
| Reversed goal | 565 | 0.041502 | 0.040156 |
| One false reward | 565 | 0.033522 | 0.033631 |
| One false sensor reading | 302 | 0.029650 | 0.030186 |
| Persistent sensor shift | 302 | 0.032686 | 0.036002 |
| Weakened motor | 278 | 0.015478 | 0.015703 |
| Changed gravity | 278 | 0.025481 | 0.024773 |
| Noisy reward | 290 | 0.028655 | 0.028336 |

All four methods produced exactly equal score vectors for 44 matched pairs immediately after the same false or persistent signal. Reversing the menu and restoring original indices preserved the choices on all 8,192 decisions for each method. Synthetic checks additionally cover padding, constant forecast offsets, exact agreement between batched and individual inference, both explicit pairwise losses and model serialization.

## Follow-up plan for fit 981

Recorded after fit 980 and before scoring fit 981. The first methods all gave the correction more than 91% weight on average. A convex blend can also fail when both forecasts agree on a bad ranking. Test a bounded additive term on top of `relative-regret` and refit that comparator on a fresh development stream. Keep the primary study unchanged.

Each follow-up learns sixteen additional coefficients, all initialized to zero. Apply a tanh to the dot product of these coefficients and the existing second-layer activations. For `relative-residual` multiply this by the menu root mean square of the centered live-minus-prior differences. For `relative-direction` multiply it by each command's own signed difference. Both allow extrapolation. They have equal total squared bounds for each menu. Only the former can adjust a command on which both centered forecasts agree while disagreeing elsewhere. Both revert to the starting ranking when all the centered scores agree. Keep the same ranking objective and training procedure. No extra observations are available.

## Follow-up results on fit 981

This is a new trained base network and a new draw of training and development worlds. The two added methods were designed after viewing fit 980. Results below use only the 8,192 new development choices and the two-step held-command rewards. All methods again scored the 44 indistinguishable pairs identically and preserved each selected command after reversing menu order.

| Scoring rule | Cost | History shuffled | Selections outside all common blends |
| --- | ---: | ---: | ---: |
| Initial prior | 0.044172 | — | 0 |
| Live | 0.029421 | — | 0 |
| Per command, ranking | 0.029543 | 0.030301 | 62 |
| Additive, common scale (`relative-residual`) | 0.029004 | 0.029921 | 546 |
| Additive, signed scale (`relative-direction`) | 0.028732 | 0.030037 | 687 |

The signed version helped 596 choices and hurt 562 versus Live. The other 7,034 choices had equal reward. Its mean change versus Live was −0.000689, with a within-fit paired interval of −0.001136 to −0.000256. The change versus the common-scale model was −0.000272, with interval −0.000666 to +0.000103. That comparison leaves the importance of the signed scale unresolved.

For `relative-direction`, the total weight on the correction is a sigmoid plus a tanh. It can range from −1 to +2. After seeing this gain, I checked three possible explanations.

- **Extrapolation.** On commands with centered disagreement above 10⁻¹² in magnitude, the mean total weight was 1.243. It exceeded 1 on 74.7% and fell below 0 on 1.48%. Clipping each score between its centered prior and centered live prediction raised cost from 0.028732 to 0.029137. A weight above 1 amplifies the adjustment, while a negative weight reverses it.
- **A stronger constant.** Even giving all constant weights from −1 to +2, in steps of 0.01, access to the development outcomes for selection, the best was 1.16 with cost 0.029282. This optimistic grid comparison is a check on the pilot. Any formal comparison needs independent tuning data.
- **Newly reachable commands.** Removing only the additive term at inference raised cost to 0.029693. The full model chose neither endpoint on 965 menus. On 687 it chose a command no common blend between 0 and 1 could select. The contribution from those 687 menus was a decrease of 0.000739 when averaged over all menus, about 77% of the difference from removing the additive term. This is a retrospective decomposition conditional on the trained choices.

The gain did not generalize to every event. After a hidden goal reversal, cost fell from 0.040594 to 0.037900. After a single false reward, it rose from 0.031143 to 0.031498. A single bad sensor reading also hurt, from 0.032391 to 0.033798. Learning to amplify a correction can be costly when the evidence is misleading. See the [confirmation plan](confirmation.md) for the independent requirements on decisions, driving and failures. This pilot alone cannot justify a change to the live controller.

## Reproduce both pilots

Run from the repository root with the [Round 9 training environment](../round-9/reproduce.md#train-one-pair) installed. The first training command below can rebuild the two relevant base files when missing. The pilots generated histories on the GPU and trained their small scoring weights on one CPU thread. Fit times in this exploratory run were about 1 to 5 seconds each and varied with concurrent work. The training scripts for the main study may use a different device.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
py=lab/.cache/r9/env/bin/python
test -x "$py" || py=lab/.cache/r7/env/bin/python
"$py" -W error -m lab.continual.adaptation.study train --cohort replication --cases original --inits 980 981 --resume
"$py" -W error -m lab.continual.trust.generate --inits 980 981 --splits train dev --device cuda --resume
"$py" -W error -m unittest -v lab.tests.test_trust_relative
folder=$(mktemp -d)
sed -n '/^```python$/,/^```$/p' research/round-10/relative.md | sed '1d;$d' > "$folder/check.py"
"$py" -W error "$folder/check.py" 980
"$py" -W error "$folder/check.py" 981
```

The generated train and development fingerprints begin with `ee50dff5f32d` and `4c4e2d972580` for fit 980, `1dd783dc2b8c` and `a9186a391d2d` for fit 981. The script prints full hashes. “Collapsed cost” averages the logits on the original variants and removes the additive term on the two follow-ups. “Trust” in the script always denotes the sigmoid alone. The extra signed-weight summary includes the added term.

<details>
<summary>Show the pilot scoring, reachability and uncertainty checks</summary>

```python
from fractions import Fraction
import sys
from pathlib import Path
import numpy as np
import torch
from time import perf_counter

from lab.continual.trust import generate, relative as r

torch.set_num_threads(1)
seed = int(sys.argv[1])
assert seed in (980, 981)
pilot = Path("lab/.cache/r10") / ("pilot" if seed == 980 else "981")
train = dict(np.load(pilot / "train.npz"))
dev = dict(np.load(pilot / "dev.npz"))
print("Data fingerprints", generate.digest(train), generate.digest(dev))
h, m, y = (dev[k] for k in ("history", "menu", "rewards"))
valid = m[..., 0] > 0
p, c = m[..., 1:3].mean(2), m[..., 3:5].mean(2)
rows = np.arange(len(y))
best = np.where(valid, y, -np.inf).max(1)


def choose(scores):
    return np.where(valid, scores, -np.inf).argmax(1)


def gap(scores):
    return best - y[rows, choose(scores)]


def reachable(row, winner):
    # For every rival, intersect the interval on which the winner
    # beats it. The earlier index wins equal scores.
    i = int(winner)
    low, high, strict_low, strict_high = 0, 1, False, False
    for j in np.flatnonzero(valid[row]):
        a = Fraction(p[row, i]) - Fraction(p[row, j])
        b = Fraction(c[row, i]) - Fraction(c[row, j])
        if a == b:
            if a < 0 or (a == 0 and j < i):
                return False
            continue
        crossing = a / (a - b)
        if b > a:
            if crossing > low:
                low, strict_low = crossing, j < i
            elif crossing == low:
                strict_low |= j < i
        else:
            if crossing < high:
                high, strict_high = crossing, j < i
            elif crossing == high:
                strict_high |= j < i
        if low > high or (low == high and (strict_low or strict_high)):
            return False
    return True


groups = {}
for i, key in enumerate(zip(*(dev[k] for k in ("layout", "family", "step", "delay", "visitor")))):
    groups.setdefault(key, []).append(i)
rng = np.random.default_rng(10802)
shuffles = []
for _ in range(10):
    order = rows.copy()
    for group in groups.values():
        order[group] = rng.permutation(group)
    shuffles.append(order)
print("Prior, live", gap(p).mean(), gap(c).mean())
print("Best fixed percent", np.argmin([gap(p + w * (c - p)).mean() for w in np.linspace(0, 1, 101)]))
costs = {"live": gap(c)}
methods = ("relative-shared", "relative-action", "relative-regret", "relative-regret-shared")
if seed == 981:
    methods = ("relative-regret", "relative-residual", "relative-direction")
for case in methods:
    start = perf_counter()
    w = r.fit(case, *(train[k] for k in ("history", "menu", "rewards")), seed=seed)
    print(case, "training seconds", perf_counter() - start)
    s = r.scores(case, w, h, m)
    first = np.isin(dev["kind"][::2], ("outlier", "sensor-blip"))
    first &= (dev["step"] - dev["event"])[::2] == 1
    print('Identical pairs', first.sum())
    assert np.array_equal(s[::2][first], s[1::2][first])
    reversed_menu = r.scores(case, w, h, m[:, ::-1])[:, ::-1]
    assert np.array_equal(choose(s), choose(reversed_menu))
    costs[case] = g = gap(s)
    trust, term = r.components(case, w, h, m)
    shuffled = [gap(r.scores(case, w, h[order], m)).mean() for order in shuffles]
    k = choose(s)
    other = np.flatnonzero((k != choose(p)) & (k != choose(c)))
    outside = np.array([i for i in other if not reachable(i, k[i])], dtype=int)
    if case in r.ADDITIVE:
        collapsed = gap(s - term)
    else:
        pool = "relative-regret-shared" if case in r.REGRET else "relative-shared"
        collapsed = gap(r.scores(pool, w, h, m))
    if case == "relative-direction":
        # Reconstruct the signed fraction away from negligible disagreements.
        _, _, prior, live, _ = r._inputs(h, m)
        denom = live - prior
        informative = valid & (np.abs(denom) > 1e-12)
        signed = trust + np.divide(term, denom, out=np.zeros_like(term), where=informative)
        assert np.allclose(s, prior + signed * denom, atol=1e-12)
        limited = np.clip(s, np.minimum(prior, live), np.maximum(prior, live))
        costs["clipped"] = gap(limited)
        print("Signed mean, below 0, above 1", signed[informative].mean(),
              (signed[informative] < 0).mean(), (signed[informative] > 1).mean())
        fixed = [gap(p + (i / 100) * (c - p)) for i in range(-100, 201)]
        idx = int(np.argmin([v.mean() for v in fixed]))
        costs["grid"] = fixed[idx]
        print("Clipped, fixed %, fixed", costs["clipped"].mean(), idx - 100, fixed[idx].mean())
    print(case, "cost, best, trust, shuffle", g.mean(), (g == 0).mean(), trust[valid].mean(), np.mean(shuffled))
    print("Third, outside, collapsed cost, change on outside", len(other), len(outside), collapsed.mean(),
          (g - collapsed)[outside].sum() / len(g))
    for label in ("drift", "reversal", "outlier", "sensor-blip", "sensor-shift", "motor", "gravity", "noise"):
        group = (dev["kind"] == label) & (dev["step"] > dev["event"])
        print(label, group.sum(), gap(c)[group].mean(), g[group].mean())

pairs = dev["episode"] // 2
assert np.all(np.bincount(pairs) == 16)
draws = np.random.default_rng(10803).integers(512, size=(10000, 512))
reference = "relative-regret" if seed == 980 else "relative-direction"
for other in costs:
    if other == reference:
        continue
    delta = costs[reference] - costs[other]
    means = np.bincount(pairs, weights=delta) / 16
    interval = np.percentile(means[draws].mean(1), [2.5, 97.5])
    print(other, (delta < 0).sum(), (delta > 0).sum(), delta.mean(), interval)
```

</details>
