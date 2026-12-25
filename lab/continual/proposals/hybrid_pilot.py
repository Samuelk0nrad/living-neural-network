"""Reproduce the learned proposal pilot and independent diagnostic controls."""

import argparse
import json
from time import perf_counter

import numpy as np

from ..trust.generate import digest
from . import dataset, hybrid, policy, spec

FITS = tuple(range(1000, 1005))
CHOSEN = "hybrid-utility"
TRAIN = (*hybrid.CASES, "no-probes", "wide-rank")
METHODS = ("baseline", *TRAIN, "swap-history", "swap-probes", "anchor", "spread")
SCORES = ("selected", "best", "predicted_gain")
ARCHIVE = spec.DATA / "hybrid-pilot.npz"
MARKER = "## Measured pilot results"
NOTE = spec.ROOT / "hybrid.md"
ROWS = 4096


def substitute(case, history, commands, probes, forecasts, scores):
    """Apply a diagnostic transformation only to the generator's inputs."""
    evidence = (history, commands)
    initial = (probes, forecasts, scores)
    if case == "no-probes":
        initial = tuple(np.zeros_like(x) for x in initial)
    elif case in ("swap-history", "swap-probes"):
        if len(probes) < 4 or len(probes) % 2:
            raise ValueError("Reassign only across complete groups of twins")
        if case == "swap-history":
            evidence = tuple(np.roll(x, 2, axis=0) for x in evidence)
        else:
            initial = tuple(np.roll(x, 2, axis=0) for x in initial)
    return (*evidence, *initial)


def extra(case, weights, history, commands, probes, forecasts, scores, noise):
    if case not in METHODS[1:]:
        raise ValueError("Unknown hybrid diagnostic")
    if case in ("spread", "anchor"):
        top = (scores == scores.max(1, keepdims=True))[..., None]
        center = (probes * top).sum(1) / top.sum(1)
        return np.tanh((center[:, None] if case == "anchor" else 0) + np.logaddexp(1, 0) * noise)
    inputs = substitute(case, history, commands, probes, forecasts, scores)
    return policy.extra(case if case in hybrid.CASES else CHOSEN, weights, *inputs, noise)


def train(case, blocks, init, device):
    if case in hybrid.CASES:
        return hybrid.fit(case, blocks, seed=init, device=device)
    prepared = []
    for block in blocks:
        x, h, a, r, s = hybrid._prepare(block, CHOSEN)
        if case == "no-probes":
            x, h = hybrid._inputs(*substitute(case, *(block[k] for k in dataset.FIELDS[:5])))
        elif case == "wide-rank":
            rank, _ = spec.rank(init)
            z = policy.ranked(rank.rule, block["history"], block["wide_forecasts"])
            s = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True).clip(min=1e-6)
        else:
            raise ValueError("Unknown pilot objective")
        prepared.append((x, h, a, r, s))
    return hybrid._fit(CHOSEN, prepared, init, device)


def run(init, device):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    blocks = dataset.load(init, "pilot")
    source = json.loads(dataset.path(init, "pilot").with_suffix(".json").read_text())
    record = {"source": np.array(source["sha256"]), "base": np.array(spec.rank(init)[1])}
    learned, seconds, peak = {}, [], []
    for case in TRAIN:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        w = train(case, blocks, init, device)
        seconds.append(perf_counter() - start)
        peak.append(torch.cuda.max_memory_allocated() if device == "cuda" else 0)
        learned[case] = w
        print(init, case, round(seconds[-1], 3), digest(w), flush=True)
    record.update(seconds=np.array(seconds), peak=np.array(peak))
    for k in learned[CHOSEN]:
        record["weights/" + k] = np.stack([w[k] for w in learned.values()])
    methods = {k: learned.get(k, learned[CHOSEN]) for k in METHODS[1:]}
    r = dataset.evaluate(methods, init, device, proposer=extra)
    for k in SCORES:
        record[k] = np.stack([r[case][k] for case in METHODS])
    record["reference"] = r["baseline"]["selected"] - r["baseline"]["gain"]
    record.update({k: r["baseline"][k] for k in ("motors", "layout", "family", "step")})
    print(init, "selected", dict(zip(METHODS, record["selected"].mean(1).round(7).tolist(), strict=True)), flush=True)
    return record


def all_fits(device):
    fits = [run(i, device) for i in FITS]
    return {
        "inits": np.array(FITS),
        "methods": np.array(METHODS),
        "device": np.array(device),
        **{k: np.stack([row[k] for row in fits]) for k in fits[0]},
    }


def validate(data):
    if tuple(data["inits"]) != FITS or tuple(data["methods"]) != METHODS:
        raise ValueError("Wrong method or seed order")
    if data["base"].tolist() != [spec.rank(i)[1] for i in FITS]:
        raise ValueError("Different frozen network")
    if len(set(data["source"])) != len(FITS):
        raise ValueError("Duplicate training inputs")
    if any(v.dtype.kind in "if" and not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite pilot result")
    n = len(FITS)
    if any(data[k].shape != (n, len(METHODS), ROWS) for k in SCORES) or data["reference"].shape != (n, ROWS):
        raise ValueError("Incomplete outcomes")
    if np.any(data["selected"] > data["best"]) or np.any(data["reference"][:, None] > data["best"] + 1e-12):
        raise ValueError("Best available score is below a measured option")
    expected = {"mean": np.zeros(40), "scale": np.zeros(40), **hybrid._init(0, 14, 40)}
    for k, v in expected.items():
        if data["weights/" + k].shape != (n, len(TRAIN), *v.shape):
            raise ValueError("Missing or incompatible pilot weights")
    if (data["weights/scale"] < 0.01).any():
        raise ValueError("Bad context scales")
    for k in ("seconds", "peak"):
        if data[k].shape != (n, len(TRAIN)) or np.any(data[k] < 0):
            raise ValueError("Missing training costs")
    from ..data import SHAPES
    from ..trust.scenes import CUTS

    for k, col in (
        ("layout", np.repeat(np.arange(4), 1024)),
        ("family", np.tile(np.repeat(np.arange(4), 256), 4)),
        ("step", np.tile(np.repeat(CUTS, 32), 16)),
        ("motors", np.repeat([m for _, m in SHAPES], 1024)),
    ):
        if data[k].shape != (n, ROWS) or not np.all(data[k] == col):
            raise ValueError("Incorrect development starts")
    chosen = max(hybrid.PRIMARY, key=lambda k: data["selected"][0, METHODS.index(k)].mean())
    if chosen != CHOSEN:
        raise ValueError("Nomination changed")


def numeric_digest(data):
    return digest({k: v for k, v in data.items() if k not in ("seconds", "peak")})


def read():
    with np.load(ARCHIVE, allow_pickle=False) as raw:
        data = dict(raw)
    validate(data)
    return data


def table(head, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)), *(line(row) for row in rows)])


def report(data):
    from . import hybrid_swaps

    offsets = hybrid_swaps.read(data)
    moves = offsets["values"]
    scored, best = (data[k].mean(2) for k in ("selected", "best"))
    chosen = METHODS.index(CHOSEN)
    main = range(1, len(FITS))

    def number(x):
        return f"{x:.6f}"

    def delta(x):
        return f"{x:+.6f}"

    score_rows = []
    each = []
    for pos, k in enumerate(METHODS):
        change = scored[:, chosen] - scored[:, pos]
        score_rows.append(
            (
                k,
                number(scored[0, pos]),
                number(best[0, pos]),
                number(scored[1:, pos].mean()),
                number(best[1:, pos].mean()),
                delta(change[1:].mean()),
                int((change[1:] > 0).sum()),
            )
        )
        each.append((k, *(delta(scored[j, pos] - scored[j, 0]) for j in main)))
    swapped = []
    for j, k in enumerate(hybrid_swaps.CONDITIONS):
        # The zero shift is repeated once in every 16-way exchange.
        for f, field in enumerate(hybrid_swaps.STAT):
            gain = (moves[:, j, 0, f] - moves[:, j, :, f].mean(1)).mean(1)
            swapped.append((k, field, *(delta(v) for v in gain), delta(gain[1:].mean())))
    sliced = []
    for key in ("motors", "layout", "step"):
        for z in np.unique(data[key]):
            mask = data[key][1:] == z
            own = data["selected"][1:, chosen][mask]
            sliced.append(
                (
                    key,
                    int(z),
                    len(own),
                    *(
                        delta((own - data["selected"][1:, METHODS.index(case)][mask]).mean())
                        for case in ("baseline", "hybrid-static", "no-probes")
                    ),
                )
            )
    costs = [
        (case, f"{np.median(data['seconds'][:, i]):.3f}", f"{data['peak'][:, i].max() / 2**20:.1f}")
        for i, case in enumerate(TRAIN)
    ]
    return (
        "\n\n".join(
            (
                MARKER,
                (
                    "**Utility was nominated.** On seed 1000, its average selected reward narrowly exceeded Energy's. "
                    "Only Cover, Energy and Utility entered the nomination. All other comparisons and pilots are diagnostics."
                ),
                (
                    "Selected is mean true reward of the command Rank picked. Best is the hindsight maximum over that same menu. "
                    "Utility lead and Wins compare Utility with that row on the four additional pilot fits only. "
                    "Each mean covers 4,096 decisions per fit. Within each fit the decisions reuse trajectories and weights."
                ),
                table(
                    [
                        "Method",
                        "1000 selected",
                        "1000 best",
                        "1001–1004 selected",
                        "1001–1004 best",
                        "Utility lead",
                        "Wins",
                    ],
                    score_rows,
                ),
                "### Did the effect repeat?",
                (
                    "The entries below are changes in selected reward from the unchanged sampler. All four later fits improved "
                    "with Utility. Energy offered better available actions on average and effectively tied on selected reward. "
                    "The difference between their mean selected scores was only "
                    f"{abs((scored[1:, chosen] - scored[1:, METHODS.index('hybrid-energy')]).mean()):.7f}."
                ),
                table(["Method", *FITS[1:]], each),
                (
                    "Utility gained over both Static and No probes on all four later fits, but most of the improvement survived "
                    "removing either source. Both controls retained access to both sources in the final scorer. The larger "
                    "losses on reassignment include the cost of mismatched inputs and cannot be attributed entirely to each "
                    "input's information content."
                ),
                "### All pair-preserving reassignments",
                (
                    "Positive means the correct match outperformed the average over all sixteen offsets, including the identity. "
                    "These rows also distinguish improving the selected command from improving the best available return."
                ),
                table(["Record", "Outcome", *FITS, "Mean 1001–1004"], swapped),
                "### When was the additional record useful?",
                (
                    "These are descriptive slices of the four follow-up pilots. Columns report Utility minus the named comparison "
                    "in selected reward. Layouts 0, 1, 2 and 3 have 1, 2, 3 and 2 motors respectively. Different motor counts also "
                    "change the number of sensors and underlying worlds. These comparisons cannot isolate the effect of adding a motor."
                ),
                table(["Slice", "Value", "Decisions", "Baseline", "Static", "No probes"], sliced),
                (
                    "On the first measured decision after three commands, the history-free generator actually led Utility. In layout 1 "
                    "the average change against Static was also negative. Under one motor the generator without probes had a small advantage. "
                    "Aggregate gains do not imply that either source helps on every layout or at every moment."
                ),
                "### Cost and reproducibility",
                (
                    "Each trained generator has 1,969 fitted parameters and 80 normalization statistics. The table shows median "
                    "fit time and maximum allocated GPU memory across five runs under concurrent load. These measurements "
                    "exclude generating data and simulating evaluation. Each run made 256 updates."
                ),
                table(["Objective", "Seconds", "Peak MiB"], costs),
                (
                    "The [pilot archive](data/hybrid-pilot.npz) contains training fingerprints, weights, resource counts, selected and "
                    "best rewards for every decision, and the score change predicted against the original winning probe. The "
                    "[offset archive](data/hybrid-swaps.npz) stores means by group of 32 for every offset. Both open with "
                    "`numpy.load(..., allow_pickle=False)`. To check the tables and matching controls without a GPU, run the "
                    "following from the repository root."
                ),
                (
                    "```sh\nexport OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.\n"
                    ".venv/bin/python -W error -m lab.continual.proposals.hybrid_swaps --check\n"
                    ".venv/bin/python -W error -m lab.continual.proposals.hybrid_pilot --check\n"
                    ".venv/bin/python -W error -m unittest lab.tests.test_proposals_hybrid\n```"
                ),
                (
                    "For a full replay use the project training environment, with the same single-thread settings. "
                    "Replace the two `--compare` options by `--run` to replace the archives. Then regenerate this section "
                    "with `hybrid_pilot --publish`. Timing and allocation are excluded from replay digests."
                ),
                f"Pilot digest `{numeric_digest(data)}`. Offset digest `{digest(offsets)}`.",
                (
                    "```sh\ngpu=lab/.cache/r7/env/bin/python\nr=lab.continual.proposals\n"
                    '"$gpu" -W error -m "$r.dataset" --inits {1000..1004} --splits pilot --resume\n'
                    '"$gpu" -W error -m "$r.hybrid_pilot" --compare\n'
                    '"$gpu" -W error -m "$r.hybrid_swaps" --compare\n```'
                ),
                (
                    "See the [pilot code](../../lab/continual/proposals/hybrid_pilot.py), [tests](../../lab/tests/test_proposals_hybrid.py) "
                    "and [main comparison protocol](protocol.md)."
                ),
            )
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("run", "compare", "check", "publish"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.run or args.compare:
        data = all_fits(args.device)
        validate(data)
        if args.compare:
            if numeric_digest(data) != numeric_digest(read()):
                raise ValueError("Pilot rerun changed trained parameters or outcomes")
        else:
            ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
            tmp = ARCHIVE.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, **data)
            tmp.replace(ARCHIVE)
    else:
        data = read()
        note = NOTE.read_text()
        text = note.split(MARKER)[0].rstrip() + "\n\n" + report(data)
        if args.publish:
            NOTE.write_text(text)
        elif note != text:
            raise ValueError("Outdated hybrid pilot tables")
    print("Validated hybrid pilot", numeric_digest(data))


if __name__ == "__main__":
    main()
