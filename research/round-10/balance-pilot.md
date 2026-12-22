# Round 10 · What if training assigns equal importance to useful and harmful feedback?

[Common protocol](protocol.md) · [Resampler](../../lab/continual/trust/balance.py) · [Tests](../../lab/tests/test_trust_balance.py)

**Keep uniform training as the reference.** Giving harmful feedback the same total training weight as useful feedback cost 4.28% to 6.16% more missed reward on ordinary development data. All three scorers became better at avoiding damage and worse at using valid corrections. Keeping every original example with a measured difference left the trade-off in place. These two generated pilots provide no basis for changing the live controller.

## Plan recorded before running the pilots

The first generated pilots strongly favored the corrected command. In the [earlier replay](../external/when-to-trust-feedback.md), the cost of switching sometimes exceeded the benefit even when the number of wins and losses looked similar. Does putting more weight on costly mistakes teach the network when feedback is misleading, or simply discourage it from using feedback?

Use two fresh exploratory base models, seeds 982 and 983. Each has 32,768 generated training decisions and a separate 8,192 development decisions. Use only these generated histories. No test body, cable mechanics, driving result or confirmation outcome enters this pilot. Fit each of the same three methods under four data allocations. Retain the original schedules, optimizer, score functions, history budget and network size. The simulator still measures the underlying rewards over 160 ms in private copies.

For each training example, find the command with the highest prior score and the one with the highest corrected score. Let `d` be the measured reward from the latter minus that from the former. Use the first command on score ties. Let `P` be the sum of all positive differences and `N` the sum of the magnitudes of all negative differences.

- **Uniform** uses every row once.
- **Root** assigns each positive row weight proportional to `1 / √P` and each negative row weight proportional to `1 / √N`. This halves the imbalance on a log scale in expectation before rounding.
- **Equal** uses `1 / P` and `1 / N`. This equalizes total positive and negative reward impact in expectation before rounding.
- **Random** takes the exact repetition counts from Equal and randomly reassigns them among nonzero rows. It tests the cost of losing examples when no preference for either side is intended.

Keep every zero-difference row once. Preserve the number of nonzero rows. Select the nearest integer allocation with at least one row of each sign, distribute copies as evenly as possible within each sign and shuffle which examples get repeated or dropped. A training set containing only one sign and ties stays unchanged. All treatments use the same eight epoch permutations of row positions. Repetition also changes the measured normalization statistics because they are part of fitting.

The three unchanged scorers are [Switch value](switch.md), [Sequence margin](sequence.md) and [Relative regret](relative.md). This comparison changes the frequency of complete histories, including all candidate outcomes. The resampler uses only the measured benefit of switching between the two forecast winners. No scenario, body, event position or other hidden variable enters the weights. At evaluation the wrapped model calls the original score function directly.

Use mean missed reward on the original development distribution as the primary diagnostic. As a sensitivity check, reweight development outcomes to have exactly equal total positive and negative impact, preserving the total mass of nonzero rows. This latter calculation uses the measured outcomes for analysis. It cannot identify a live decision rule or represent a real-world performance estimate.

Report the fraction of total available gains captured where switching helped and the fraction of total damage avoided where switching hurt. Compare to shuffles that reassign history among visits with the same training layout, physical family, delay, checkpoint and visitor strategy, keeping the pending menu fixed. Use ten permutations shared across the methods. Check identical first surprises and report subsequent reactions by observation count. These are exploratory results on two trained fits. Do not select a controller from this diagnostic.

## Follow-up plan after the four original allocations

Equal performed worse on all six original-distribution comparisons. It discarded about 4,000 useful examples per fit while keeping over 22,000 rows on which the proposed commands earned the same reward. Test whether that loss of information explains the trade-off, reusing only these two pilot datasets.

- **Keep** leaves every example with a nonzero difference in place. Fill random zero-difference positions with examples from whichever sign has lower total impact. Set the number of extra copies to the absolute difference in total impact divided by the lower side's average impact magnitude, rounded to the closest integer and capped by the available zero rows.
- **Replay** fills precisely the same slots with the same repeat counts, reassigning the repeated identities randomly among all nonzero examples.

The two follow-ups keep the same total fit budget. A zero difference between endpoint winners does not guarantee a zero training signal for the full menu or an intermediate blend. Keep and Replay both change that part of training.

## What changed in training

Each of the 36 fits ran 1,024 optimizer updates using eight passes and batches of 256. Positive and negative count the training examples where the corrected command helped or hurt. Unique counts distinct source rows. The last column is the observed ratio of total gains to total losses after resampling. The same indices apply to all three scorers.

| Seed | Allocation | Positive | Negative | Tied | Unique | Gains / losses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 982 | Uniform | 7,507 | 2,937 | 22,324 | 32,768 | 5.124 |
| 982 | Root | 5,539 | 4,905 | 22,324 | 30,800 | 2.264 |
| 982 | Equal | 3,476 | 6,968 | 22,324 | 28,737 | 1.013 |
| 982 | Random | 7,477 | 2,967 | 22,324 | 28,737 | 5.239 |
| 982 | Keep | 7,507 | 15,050 | 10,211 | 20,655 | 1.001 |
| 982 | Replay | 16,330 | 6,227 | 10,211 | 20,655 | 5.312 |
| 983 | Uniform | 7,272 | 2,847 | 22,649 | 32,768 | 5.311 |
| 983 | Root | 5,319 | 4,800 | 22,649 | 30,815 | 2.322 |
| 983 | Equal | 3,286 | 6,833 | 22,649 | 28,782 | 1.012 |
| 983 | Random | 7,293 | 2,826 | 22,649 | 28,782 | 5.636 |
| 983 | Keep | 7,272 | 15,121 | 10,375 | 20,494 | 1.001 |
| 983 | Replay | 16,029 | 6,364 | 10,375 | 20,494 | 5.181 |

## What changed in the decisions

Lower cost is better. Cost is the measured reward of the best valid command minus that of the chosen command, averaged across menus. The pooled columns cover 16,384 development decisions. The **Prior** chooses from the pretrained predictions alone and costs 0.044467. **Live** always uses the corrected predictions and costs 0.030586. Both cost 0.035822 in the equal-impact calculation by construction.

On seed 982, switching helped 1,909 times and hurt 752 times. Total gains outweighed total harm by a factor of 5.09. For 983, the corresponding values were 1,678, 686 and 4.73. Gains retained measures how much of the available reward improvement over Prior the model captures on positive rows. Losses avoided measures the reward recovered over Live on negative rows, relative to the available recovery. Both percentages weight reward magnitude. A scorer can choose a third command, so the script also accounts separately for any gain on tied rows.

| Scorer | Allocation | Fit 982 | Fit 983 | Pooled | Equal impact | Gains retained | Losses avoided | Shuffled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | Uniform | 0.030909 | 0.030248 | 0.030578 | 0.035202 | 98.1% | 9.5% | 0.030696 |
| Switch | Root | 0.031231 | 0.030714 | 0.030972 | 0.033528 | 90.1% | 37.9% | 0.031880 |
| Switch | Equal | 0.033216 | 0.031709 | 0.032462 | 0.032777 | 77.0% | 60.0% | 0.033537 |
| Switch | Random | 0.030900 | 0.030248 | 0.030574 | 0.035060 | 97.7% | 11.6% | 0.030769 |
| Switch | Keep | 0.033156 | 0.032048 | 0.032602 | 0.032817 | 76.1% | 60.4% | 0.033875 |
| Switch | Replay | 0.030966 | 0.030371 | 0.030669 | 0.034460 | 95.2% | 21.5% | 0.031185 |
| Sequence | Uniform | 0.031170 | 0.030313 | 0.030741 | 0.034194 | 93.8% | 26.0% | 0.031252 |
| Sequence | Root | 0.031816 | 0.030738 | 0.031277 | 0.032949 | 86.1% | 48.9% | 0.032086 |
| Sequence | Equal | 0.032896 | 0.031714 | 0.032305 | 0.032027 | 75.8% | 70.5% | 0.033578 |
| Sequence | Random | 0.031064 | 0.030342 | 0.030703 | 0.034221 | 94.1% | 25.5% | 0.031217 |
| Sequence | Keep | 0.033310 | 0.031469 | 0.032389 | 0.032099 | 75.4% | 69.9% | 0.033794 |
| Sequence | Replay | 0.031129 | 0.030161 | 0.030645 | 0.034036 | 94.0% | 27.8% | 0.031266 |
| Relative | Uniform | 0.030554 | 0.030140 | 0.030347 | 0.034520 | 97.7% | 18.1% | 0.030885 |
| Relative | Root | 0.031139 | 0.030387 | 0.030763 | 0.033411 | 91.2% | 38.1% | 0.031850 |
| Relative | Equal | 0.032436 | 0.030854 | 0.031645 | 0.032862 | 83.2% | 52.7% | 0.032863 |
| Relative | Random | 0.030621 | 0.030081 | 0.030351 | 0.034284 | 96.9% | 21.8% | 0.030989 |
| Relative | Keep | 0.032123 | 0.031037 | 0.031580 | 0.032867 | 83.6% | 52.3% | 0.033103 |
| Relative | Replay | 0.030604 | 0.030013 | 0.030309 | 0.033992 | 96.3% | 25.9% | 0.031053 |

**The decision depends on which situations occur.** Sequence with Equal avoided 70.5% of the harm, up from 26.0%, while keeping 75.8% of possible gains, down from 93.8%. Equal improved the equal-impact diagnostic for all three scorers on both seeds. On ordinary development data even the milder Root allocation cost 1.29% to 1.74% extra across the three scorers.

**Losing useful examples explains little of the difference.** Keep increased ordinary pooled cost by 6.62%, 5.36% and 4.06% for Switch, Sequence and Relative. Random and Replay stayed within 0.13% and 0.32% of Uniform respectively. Repetition and changed normalization remain possible contributors. The controls point to the choice of which examples to repeat as the main influence here.

**The new decisions use some history.** Shuffled is ordinary pooled cost after replacing history within matched groups. Every scorer with Equal or Keep did worse when shuffled. The replacement can make the history inconsistent with the current menu, so this alone cannot establish that the models recognize a particular event.

For a second check, take just the binary Switch decisions where Prior and Live disagree. Randomly reassign the choices within the same matched groups, preserving how often the model used Live. The script computes the expected cost of this reassignment over all rows. With Equal, Switch chose Live 58.5% and 58.3% of the time on the two seeds, down from Uniform’s 92.3% and 87.5%. Its observed costs of 0.033216 and 0.031709 beat the respective reassigned costs of 0.034605 and 0.032952. Selectivity helped, yet it left too many valuable corrections unused.

## Where the trade-off appears

Both tables below show **extra missed reward per 1,000 decisions** relative to the same scorer trained with Uniform. Positive means worse. E denotes Equal and K denotes Keep. The centered and shifted goals include all visits. For changing conditions these tables start at the first new report. The main table also includes pre-event visits.

| Scenario | Choices | Switch E | Switch K | Sequence E | Sequence K | Relative E | Relative K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One false reward | 1,172 | +7.288 | +7.039 | +3.140 | +2.728 | +3.600 | +3.737 |
| Goal reversal | 1,172 | +0.323 | -0.258 | +0.749 | +0.732 | +1.225 | +0.490 |
| Shifted goal | 3,072 | +3.005 | +3.523 | +3.270 | +3.360 | +2.297 | +2.318 |
| Centered goal | 3,072 | +0.602 | +0.840 | +0.594 | +0.678 | +0.450 | +0.432 |
| One bad reading | 572 | +1.844 | +1.877 | +0.723 | +0.557 | +0.835 | +0.259 |
| Sensor offset | 572 | +4.323 | +5.062 | +4.693 | +5.628 | +5.131 | +4.144 |
| Drifting goal | 582 | -3.128 | -3.315 | -3.202 | -2.747 | -2.634 | -2.607 |
| Gravity | 584 | +1.326 | +2.300 | +1.246 | +1.382 | +1.881 | +1.384 |
| Weakened motor | 584 | +0.831 | +0.860 | +0.412 | +0.455 | +0.644 | +1.073 |
| Reward noise | 582 | +4.548 | +1.349 | +2.220 | +2.433 | +1.887 | +1.506 |

The drifting goal was the only scenario where all six displayed comparisons improved. A single false reward, a persistent sensor offset and ordinary goal shifts all became more costly.

### After the first surprising report

The paired episodes share observations and forecasts through the first report. Every fit produced exactly identical scores within those pairs, across 700 paired checkpoints on 982 and 721 on 983. Of these, 93 pairs were at the first surprising report, 63 reward pairs and 30 sensor pairs. A false report and a real reversal can already have different true rewards at that point. A difference in cost between them does not establish that the model can tell them apart.

| Event | Reports seen | Choices | Switch E | Switch K | Sequence E | Sequence K | Relative E | Relative K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One false reward | 1 | 63 | +0.997 | +1.214 | -1.373 | -0.219 | -0.721 | -0.383 |
| One false reward | 2–4 | 210 | +5.348 | +5.267 | +0.163 | +0.312 | -2.490 | -2.605 |
| One false reward | 5–8 | 239 | +7.029 | +7.905 | +2.021 | +1.770 | +0.712 | +1.791 |
| One false reward | 9+ | 660 | +8.600 | +7.846 | +4.924 | +4.125 | +6.996 | +6.853 |
| Goal reversal | 1 | 63 | -9.718 | -9.707 | -4.172 | -4.602 | -2.111 | -2.931 |
| Goal reversal | 2–4 | 210 | -7.866 | -8.349 | -2.881 | -1.728 | +0.500 | -1.515 |
| Goal reversal | 5–8 | 239 | -5.449 | -7.076 | -3.598 | -2.653 | -3.216 | -2.886 |
| Goal reversal | 9+ | 660 | +5.976 | +5.687 | +3.947 | +3.250 | +3.383 | +2.677 |
| One bad reading | 1 | 30 | +2.941 | +2.788 | -1.862 | -2.046 | +0.917 | -3.407 |
| One bad reading | 2–4 | 109 | +1.202 | +3.076 | +1.041 | +1.911 | +1.067 | +0.722 |
| One bad reading | 5–8 | 117 | +0.665 | -0.704 | -1.804 | -0.773 | -0.671 | -1.849 |
| One bad reading | 9+ | 316 | +2.398 | +2.333 | +1.794 | +0.830 | +1.304 | +1.229 |
| Sensor offset | 1 | 30 | +2.941 | +2.788 | -1.862 | -2.046 | +0.917 | -3.407 |
| Sensor offset | 2–4 | 109 | +4.984 | +5.709 | +6.909 | +8.682 | +7.003 | +3.234 |
| Sensor offset | 5–8 | 117 | +1.227 | -1.235 | -2.056 | -0.045 | -3.017 | -0.637 |
| Sensor offset | 9+ | 316 | +5.371 | +7.387 | +7.050 | +7.404 | +7.902 | +6.944 |

After two to four reports of a real reversal, Equal reduced Switch cost from 0.059581 to 0.051715. After nine or more reports it increased that cost from 0.034984 to 0.040960. At that later point Equal and Keep lost to Uniform on every displayed event and scorer. This is a concrete risk when repeated valid feedback is needed for adaptation.

The comparisons use identical checkpoints across scorers. Different bins can contain different situations, and the original drivers generated all subsequent visits. This study measures decisions on recorded histories. Determining recovery during autonomous control needs fresh closed-loop trials. Only two independently trained models contributed to each comparison, with correlated checkpoints within episodes. The follow-up controls reused their development data.

The next useful test would vary how often genuinely misleading and informative experiences occur during data generation, then evaluate on fresh independent runs. Choosing the training ratio from the desired answer would bake the presumed frequency of harmful feedback into the sampling policy.

## Reproduce the two pilots

Run from the project root using the [training environment](../round-9/reproduce.md#train-one-pair). Training the existing shared networks and generating the two simulator splits used the GPU. The 36 post-training fits use CPU training with one math thread per process. Existing compatible files can be reused.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
py=lab/.cache/r9/env/bin/python
test -x "$py" || py=lab/.cache/r7/env/bin/python
"$py" -W error -m lab.continual.adaptation.study train --cohort replication --cases original --inits 982 983 --resume
"$py" -W error -m lab.continual.trust.generate --inits 982 983 --splits train dev --device cuda --resume
"$py" -W error -m unittest -v lab.tests.test_trust_balance
out=$(mktemp -d)
sed -n '/^```python$/,/^```$/p' research/round-10/balance-pilot.md | sed '1d;$d' > "$out/replay.py"
"$py" -u -W error "$out/replay.py" 982 "$out" > "$out/982.log"
"$py" -u -W error "$out/replay.py" 983 "$out" > "$out/983.log"
"$py" -W error "$out/replay.py" "$out" | tee "$out/results.log"
```

A second run on the same generated arrays reproduced every sampled index, every ordinary and shuffled command selection and the complete report exactly. The two fit logs include input fingerprints, paired-history checks, costs and elapsed training seconds. The `choices-*.npz` files contain the sampled training indices and the development selections before and after each history shuffle. The report evaluates costs using the actual selected command at every checkpoint. The two data fingerprints begin with `02ed042db126` and `5904e004f988` for 982, `640d5c290e30` and `f7e4c6377eee` for 983.

The `Cost` lines show original cost, equal-impact cost, gains retained, losses avoided, mean cost after shuffling and the contribution from endpoint ties per menu. `Scene` and `Time` lines give group size and the absolute costs of Prior, Live, Uniform, Root, Equal, Random, Keep and Replay in that order. `Time` uses each bin’s lower bound. The delta tables above subtract Uniform and multiply by 1,000.

<details>
<summary>Show the full trace and analysis script</summary>

```python
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from lab.continual.trust import balance as b
from lab.continual.trust import generate


def train_seed(seed, out):
    import torch

    torch.set_num_threads(1)
    assert seed in (982, 983)
    folder = Path("lab/.cache/r10") / str(seed)

    def load(split):
        meta = json.loads((folder / (split + ".json")).read_text())
        data = dict(np.load(folder / (split + ".npz")))
        assert generate.digest(data) == meta["sha256"]
        assert meta["settings"]["split"] == split and meta["settings"]["init"] == seed
        print(seed, split, meta["sha256"], flush=True)
        return data

    train, dev = load("train"), load("dev")
    h, m, y = (dev[k] for k in ("history", "menu", "rewards"))
    args = tuple(train[k] for k in ("history", "menu", "rewards"))
    valid = m[..., 0] > 0
    row = np.arange(len(y))
    best = np.where(valid, y, -np.inf).max(1)
    groups = {}
    for i, key in enumerate(zip(*(dev[k] for k in ("layout", "family", "step", "delay", "visitor")))):
        groups.setdefault(key, []).append(i)
    rng = np.random.default_rng([seed, 11012])
    orders = []
    for _ in range(10):
        order = row.copy()
        for group in groups.values():
            order[group] = rng.permutation(group)
        orders.append(order)

    twins = np.isin(dev["kind"][::2], ("outlier", "sensor-blip"))
    before = twins & ((dev["step"] - dev["event"])[::2] <= 1)
    print("Identical through first report", before.sum())
    for x in (h, m):
        assert np.array_equal(x[::2][before], x[1::2][before])

    def choose(s):
        return np.where(valid, s, -np.inf).argmax(1)

    archive = {}
    for mode in b.MODES:
        indices = b.indices(mode, args[1], args[2], seed=seed)
        archive[mode] = indices
        for kind, (module, original) in b.BASES.items():
            name = f"balance-{mode}-{kind}"
            method, case = (module, original) if mode == "uniform" else (b, name)
            start = perf_counter()
            w = method.fit(case, *args, seed=seed)
            seconds = perf_counter() - start
            s = method.scores(case, w, h, m)
            assert np.isfinite(s).all()
            assert np.array_equal(s[::2][before], s[1::2][before])
            k = choose(s)
            archive[name] = k
            archive[name + "-shuffle"] = np.array([choose(method.scores(case, w, h[order], m)) for order in orders])
            print(seed, name, (best - y[row, k]).mean(), round(seconds, 3), flush=True)
    np.savez(out / f"choices-{seed}.npz", **archive)


def load(seed, out):
    source = Path("lab/.cache/r10") / str(seed)
    train = dict(np.load(source / "train.npz"))
    dev = dict(np.load(source / "dev.npz"))
    k = dict(np.load(out / f"choices-{seed}.npz"))
    d = b.differences(train["menu"], train["rewards"])
    for mode in b.MODES:
        ids = k[mode]
        assert np.array_equal(ids, b.indices(mode, train["menu"], train["rewards"], seed=seed))
        z = d[ids]
        print(
            "Allocation",
            seed,
            mode,
            (z > 0).sum(),
            (z < 0).sum(),
            (z == 0).sum(),
            len(np.unique(ids)),
            round(-z[z > 0].sum() / z[z < 0].sum(), 4),
        )
    m, y = dev["menu"], dev["rewards"]
    valid = m[..., 0] > 0
    row = np.arange(len(y))
    prior, live = [np.where(valid, x, -np.inf).argmax(1) for x in (m[..., 1:3].mean(2), m[..., 3:5].mean(2))]
    best = np.where(valid, y, -np.inf).max(1)
    delta = b.differences(m, y)
    positive, negative = delta > 0, delta < 0
    p, n = delta[positive].sum(), -delta[negative].sum()
    w = np.where(positive, n, p)
    w[delta != 0] /= w[delta != 0].mean()
    w[delta == 0] = 1.0
    assert np.isclose(w @ delta, 0) and np.isclose(w.sum(), len(y))
    rel = dev["step"] - dev["event"]
    print("Development", seed, positive.sum(), negative.sum(), len(y), p, n, p / n)
    print("Paired first reports", seed, np.sum(np.isin(dev["kind"], ["outlier", "sensor-blip"]) & (rel == 1)))
    data = {"kind": dev["kind"], "time": rel, "weight": w, "delta": delta}
    for name in ("prior", "live", *[f"balance-{mode}-{kind}" for kind in b.BASES for mode in b.MODES]):
        picks = {"prior": prior, "live": live}.get(name)
        if picks is None:
            picks = k[name]
            data[name + "-shuffle"] = best - y[row[None], k[name + "-shuffle"]].mean(0)
        data[name] = best - y[row, picks]
    matched = {}
    for i, block in enumerate(zip(*(dev[j] for j in ("layout", "family", "step", "delay", "visitor")))):
        if prior[i] != live[i]:
            matched.setdefault(block, []).append(i)
    for mode in b.MODES:
        use = k[f"balance-{mode}-switch"] == live
        p_live = np.zeros_like(delta)
        for group in matched.values():
            p_live[group] = use[group].mean()
        expected = best - y[row, prior] - p_live * delta
        print("Reassigned switch", seed, mode, use[prior != live].mean(), expected.mean())
    return data


def report(out):
    parts = [load(seed, out) for seed in (982, 983)]
    all_rows = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    for idx, part in zip((982, 983, "both"), (*parts, all_rows)):
        delta = part["delta"]
        pos, neg = delta > 0, delta < 0
        p, n = delta[pos].sum(), -delta[neg].sum()
        for name in ("prior", "live", *[f"balance-{mode}-{kind}" for kind in b.BASES for mode in b.MODES]):
            cost = part[name]
            gain = (part["prior"] - cost)[pos].sum() / p
            avoid = (part["live"] - cost)[neg].sum() / n
            tied = (part["live"] - cost)[delta == 0].sum()
            assert np.isclose((part["live"] - cost).sum(), (gain - 1) * p + avoid * n + tied)
            measures = (
                cost.mean(),
                np.mean(part["weight"] * cost),
                gain,
                avoid,
                part.get(name + "-shuffle", cost).mean(),
                tied / len(delta),
            )
            print("Cost", idx, name, *(f"{v:.8f}" for v in measures))

    kind, rel = all_rows["kind"], all_rows["time"]
    for model in b.BASES:
        names = ("prior", "live", *[f"balance-{mode}-{model}" for mode in b.MODES])
        for label in np.unique(kind):
            mask = kind == label
            if label not in ("center", "shifted"):
                mask &= rel >= 1
            print("Scene", model, label, mask.sum(), *(f"{all_rows[k][mask].mean():.6f}" for k in names))
        for label in ("outlier", "reversal", "sensor-blip", "sensor-shift"):
            for lo, hi in ((1, 1), (2, 4), (5, 8), (9, 100)):
                mask = (kind == label) & (rel >= lo) & (rel <= hi)
                print("Time", model, label, lo, mask.sum(), *(f"{all_rows[k][mask].mean():.6f}" for k in names))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        train_seed(int(sys.argv[1]), Path(sys.argv[2]))
    else:
        report(Path(sys.argv[1]))
```

</details>
