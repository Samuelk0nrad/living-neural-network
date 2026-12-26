"""Five seconds of matched flight after a wire reversal at 1, 3 or 6 seconds."""

import json
from pathlib import Path

import numpy as np

from lab.continual.loop import change_flight as change

MODELS = ("copy-flip-a-plain", "copy-steady-a-plain")
PACKETS = (25, 75, 150)
HZ = 50


def _panels(directory, weights):
    if any(name not in weights for name in MODELS):
        raise ValueError("Missing checkpoint digest for reversal age comparison")
    expected = dict(
        change.PROTOCOL,
        seed=2637000,
        batch=256,
        pack=2,
        seconds=11,
        channels=[12],
        modes=["steady", "single", "double"],
        device="cpu",
        models=list(MODELS),
        weights=[weights[name] for name in MODELS],
    )
    panels = {}
    for at in PACKETS:
        with np.load(Path(directory) / f"age-{at}.npz", allow_pickle=False) as archive:
            data = dict(archive)
        meta = change.validate(data)
        if not panels:
            if not meta["torch"].strip():
                raise ValueError("Missing simulator version")
            expected["torch"] = meta["torch"]
            lag, ports, steady = data["lag"], data["ports"], data["trace"][:, 0, 0]
        expected["at"] = at
        if json.dumps(meta, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Unexpected protocol or checkpoint at packet {at}")
        if (
            not np.array_equal(data["lag"], lag)
            or not np.array_equal(data["ports"], ports)
            or not np.array_equal(data["trace"][:, 0, 0], steady)
        ):
            raise ValueError(f"Unpaired reversal ages at packet {at}")
        panels[at] = data["trace"][:, 0]
    return panels, lag


def summary(directory, weights):
    """Count clear and final holds from all launches. Only first flights can regain."""
    panels, lag = _panels(directory, weights)
    rows = []
    for i, name in enumerate(MODELS):
        for at, trace in panels.items():
            t = 2 * at
            alive = (trace[i, 0, :, :t] != 2).all(1)
            for ms, mask in ((None, np.ones_like(lag)), (0, ~lag), (40, lag)):
                selected = mask & alive
                row = {
                    "name": name,
                    "at": at,
                    "age_s": at // 25,
                    "lag_ms": ms,
                    "launches": int(mask.sum()),
                    "survived": int(selected.sum()),
                }
                for mode, branch in zip(change.MODES, trace[i], strict=True):
                    # Drop pre-change contacts before testing the preceding second.
                    # _row stops credit at first contact, including mid-window relaunches.
                    counts, _ = change._row(branch[selected, : t + 5 * HZ], None, t)
                    row[mode] = {
                        "clear": row["survived"] - counts["contact"],
                        **{k: counts[k] for k in ("final_hold", "prior_hold", "prior_lost", "prior_regained")},
                    }
                row["prior_hold"] = row["steady"]["prior_hold"]
                rows.append(row)
    return rows


def results(directory, weights):
    """Return a Markdown table with matched five-second outcomes and delay strata."""
    lines = [
        (
            "Each cell shows **clear · final hold · regained/lost** five seconds after the indicated switch. "
            "Clear and final hold use all starts. Clear requires no contact since launch. "
            "Final hold also requires stability throughout the last second. "
            "Prior counts first flights stable throughout the preceding second. "
            "Regained counts those that lost that hold and recovered for a full second before first contact. "
            "A dash means no prior holders lost stability."
        ),
        "",
        "| Controller | Switch (s) | Lag (ms) | Starts | Prior | Steady | Single | Double |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def cell(mode):
        lost = mode["prior_lost"]
        regained = f"{mode['prior_regained']}/{lost}" if lost else "—"
        return f"{mode['clear']} · {mode['final_hold']} · {regained}"

    for row in summary(directory, weights):
        lag = "all" if row["lag_ms"] is None else row["lag_ms"]
        values = [row["name"], row["age_s"], lag, row["launches"], row["prior_hold"]]
        values.extend(cell(row[m]) for m in change.MODES)
        lines.append("| " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines) + "\n"


def main():
    import hashlib

    root = Path(__file__).resolve().parents[3] / "research/round-12/local-study"
    weights = {k: hashlib.sha256((root / "students" / (k + ".npz")).read_bytes()).hexdigest() for k in MODELS}
    print(results(root / "changes", weights), end="")


if __name__ == "__main__":
    main()
