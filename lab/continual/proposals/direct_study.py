"""Small direct generation trials and matched reassignments on generated development worlds."""

import argparse
import json
from time import perf_counter

import numpy as np

from ..trust import generate
from . import dataset, direct, spec

SEEDS = tuple(range(1000, 1005))
CACHE = spec.CACHE / "direct"
ARCHIVE = spec.DATA / "direct-pilot.json"
STATIC = ("independent", "uniform", "sign")
SHIFTS = tuple(f"shift-{i}" for i in range(1, dataset.SPLITS["dev"][0] // 2))
FIELDS = ("selected", "best", "predicted_gain", "gain")
METHODS = ("baseline", *direct.CASES, *STATIC, "reassigned")


def alternatives(case, weights, history, commands, noise):
    if case == "independent":
        return noise * np.abs(noise).max(-1, keepdims=True)
    if case == "uniform":
        return noise
    if case == "sign":
        return np.sign(noise)
    if case in SHIFTS:
        # Keep the members of each simulator pair together within one family, layout and step.
        offset = 2 * int(case.split("-")[1])
        history, commands = (np.roll(v, offset, axis=0) for v in (history, commands))
        case = "direct-select"
    return direct.propose(case, weights, history, commands, noise)


def measure(seed, device):
    import torch

    torch.set_num_threads(1)
    blocks = dataset.load(seed, "pilot")
    training = {}
    methods = {}
    for case in direct.CASES:
        start = perf_counter()
        w = direct.fit(case, blocks, seed=seed, device=device)
        training[case] = {"seconds": perf_counter() - start, "weights": generate.digest(w)}
        methods[case] = w
    methods.update({name: {} for name in STATIC})
    methods.update({name: methods["direct-select"] for name in SHIFTS})
    magnitudes = {k: [] for k in methods}

    def propose(case, w, h, u, probes, forecasts, probe_scores, noise):
        x = alternatives(case, w, h, u, noise)
        if not (x.shape == noise.shape and (abs(x) <= 1).all()):
            raise ValueError("Invalid generated menu")
        magnitudes[case].append(abs(x).reshape(-1))
        return x

    rows = dataset.evaluate(methods, init=seed, device=device, proposer=propose)
    motors = rows["baseline"]["motors"]
    result = {"seed": seed, "device": device, "rank": spec.rank(seed)[1], "training": training}
    result["draws"] = json.loads(dataset.path(seed, "pilot").with_suffix(".json").read_text())["sha256"]
    result["dev"] = {k: generate.digest(row) for k, row in rows.items()}
    result["magnitude"] = {}
    for case in (*direct.CASES, *STATIC):
        x = np.concatenate(magnitudes[case])
        result["magnitude"][case] = [float(np.median(x)), float((x > 0.95).mean())]
    # The sixteen cyclic assignments give the expectation over a uniform
    # reassignment of paired records for every additive measurement.
    rows["reassigned"] = {
        field: np.mean([rows[k][field] for k in ("direct-select", *SHIFTS)], axis=0) for field in FIELDS
    }
    result["groups"] = {}
    for group in range(4):
        take = (motors == group) if group else np.ones(len(motors), dtype=bool)
        result["groups"][str(group)] = {
            k: {field: float(rows[k][field][take].mean()) for field in FIELDS} for k in METHODS
        }
    result["assignments"] = [float(rows[k]["selected"].mean()) for k in ("direct-select", *SHIFTS)]
    return result


def collect(device):
    CACHE.mkdir(parents=True, exist_ok=True)
    docs = []
    for seed in SEEDS:
        start = perf_counter()
        row = measure(seed, device)
        (CACHE / f"study-{seed}.json").write_text(json.dumps(row, allow_nan=False, indent=2) + "\n")
        print(
            seed,
            {k: round(v["selected"], 7) for k, v in row["groups"]["0"].items()},
            round(perf_counter() - start, 1),
            flush=True,
        )
        docs.append(row)
    return docs


PAGE = spec.ROOT / "direct.md"
MARKER = "## Development results"


def validate(docs):
    if tuple(r["seed"] for r in docs) != SEEDS:
        raise ValueError("Incomplete pilot selection")
    for row in docs:
        if row["rank"] != spec.rank(row["seed"])[1] or set(row["training"]) != set(direct.CASES):
            raise ValueError("Unmatched rank or generator")
        if set(row["dev"]) != {"baseline", *direct.CASES, *STATIC, *SHIFTS}:
            raise ValueError("Missing pilot evaluations")
        keys = [row["draws"], *row["dev"].values(), *(w["weights"] for w in row["training"].values())]
        if any(len(s) != 64 or len(bytes.fromhex(s)) != 32 for s in keys):
            raise ValueError("Unexpected data fingerprint")
        if not all(0 < w["seconds"] < np.inf for w in row["training"].values()):
            raise ValueError("Invalid training time")
        if set(row["magnitude"]) != {*direct.CASES, *STATIC}:
            raise ValueError("Missing generated amplitudes")
        for mag in row["magnitude"].values():
            if len(mag) != 2 or not all(0 <= v <= 1 for v in mag):
                raise ValueError("Invalid generated amplitudes")
        g = row["groups"]
        if set(g) != set("0123") or any(set(x) != set(METHODS) for x in g.values()):
            raise ValueError("Missing motor groups")
        for item in g.values():
            anchor = item["baseline"]["selected"] - item["baseline"]["gain"]
            for score in item.values():
                if set(score) != set(FIELDS) or not all(np.isfinite(v) for v in score.values()):
                    raise ValueError("Invalid pilot score")
                if not -1 <= score["selected"] <= score["best"] + 1e-12 <= 1 + 1e-12:
                    raise ValueError("Invalid true reward")
                if abs(score["selected"] - score["gain"] - anchor) > 1e-12:
                    raise ValueError("Different anchor decision")
        for case in METHODS:
            for field in FIELDS:
                by_motor = [g[m][case][field] for m in "1223"]
                if abs(np.mean(by_motor) - g["0"][case][field]) > 1e-12:
                    raise ValueError("Invalid allocation across motor counts")
        shifts = row["assignments"]
        if (
            len(shifts) != 16
            or not all(-1 <= v <= 1 for v in shifts)
            or shifts[0] != g["0"]["direct-select"]["selected"]
            or abs(np.mean(shifts) - g["0"]["reassigned"]["selected"]) > 1e-12
        ):
            raise ValueError("Reassigned mean does not match the paired shifts")
    return docs


def tables(docs):
    validate(docs)

    def values(case, field="selected", m=0):
        return np.array([r["groups"][str(m)][case][field] for r in docs])

    lines = [
        MARKER,
        "",
        "Fit 1000 selected the primary case. The four later fits are diagnostic. Each reported value averages the indicated fits equally. Higher true reward is better. The best available score uses private simulator copies and cannot drive the controller.",
        "",
        "| Generator | Selected 1000 | Best 1000 | Selected 1001–1004 | Best 1001–1004 | Wins vs baseline on later fits |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    baseline = values("baseline")
    select = values("direct-select")
    for case in METHODS:
        y = values(case)
        best = values(case, "best")
        wins = "—" if case == "baseline" else f"{(y[1:] > baseline[1:]).sum()} / 4"
        lines.append(f"| {case} | {y[0]:.6f} | {best[0]:.6f} | {y[1:].mean():.6f} | {best[1:].mean():.6f} | {wins} |")
    lines += [
        "",
        "### Did selecting with the right record help?",
        "",
        "Entries give the actual reward of direct-select minus the comparison on the same histories. Each fit column covers 4,096 decisions. The last three columns use the four later fits, split by motor count.",
        "",
        "| Against | 1000 | 1001 | 1002 | 1003 | 1004 | One motor | Two motors | Three motors |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in ("baseline", "direct-value", "direct-static", "reassigned", "uniform", "sign"):
        parts = [*list(select - values(case))]
        parts.extend((values("direct-select", m=m) - values(case, m=m))[1:].mean() for m in range(1, 4))
        lines.append(f"| {case} | " + " | ".join(f"{n:+.6f}" for n in parts) + " |")
    lines += [
        "",
        "### How large were the generated commands?",
        "",
        "These are averages of per-fit summaries over seeds 1001–1004. Magnitudes use only the generated coordinates. Each row excludes the nine common probes. Wall time is the median of the four post-training runs, including input preparation and any wide scoring, during concurrent work on the local GPU.",
        "",
        "| Generator | Median magnitude | Above 0.95 | Seconds |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case in (*direct.CASES, *STATIC):
        magnitude, fraction = np.mean([r["magnitude"][case] for r in docs[1:]], axis=0)
        t = "—"
        if case in direct.CASES:
            t = f"{np.median([r['training'][case]['seconds'] for r in docs[1:]]):.3f}"
        lines.append(f"| {case} | {magnitude:.4f} | {100 * fraction:.2f}% | {t} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run", action="store_true", help="Refit all pilots and write the local measurements")
    parser.add_argument("--publish", action="store_true", help="Publish the local measurements and rebuild the report")
    parser.add_argument(
        "--compare", action="store_true", help="Compare the local measurements to the archive, excluding timing"
    )
    args = parser.parse_args()
    if args.run:
        collect(args.device)
    if args.publish and args.compare:
        raise ValueError("Compare the measurements before publishing")
    if args.publish or args.compare:
        local = validate([json.loads((CACHE / f"study-{seed}.json").read_text()) for seed in SEEDS])
        if args.publish:
            text = PAGE.read_text().split(MARKER)[0].rstrip() + "\n\n" + tables(local)
            ARCHIVE.write_text(json.dumps(local, allow_nan=False, indent=2) + "\n")
            PAGE.write_text(text)
        if args.compare:
            source = validate(json.loads(ARCHIVE.read_text()))
            for a, b in zip(local, source, strict=True):
                for case in direct.CASES:
                    a["training"][case]["seconds"] = b["training"][case]["seconds"]
                if a != b:
                    raise ValueError("Replayed measurements changed")
    if not args.run or args.publish or args.compare:
        if not PAGE.read_text().endswith(tables(json.loads(ARCHIVE.read_text()))):
            raise ValueError("Stale direct pilot report")
        print("Verified five direct pilots and all sixteen paired assignments per fit")


if __name__ == "__main__":
    main()
