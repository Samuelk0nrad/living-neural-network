"""Paired decisions and descriptive exposure statistics for precommitted, hidden tasks."""

from itertools import product

import numpy as np

from . import blind_panel as p
from . import statistics


def aggregate(rows):
    reward, late, events, power, ticks, total = rows.reshape(-1, len(p.FIELDS)).T
    if not len(reward) or not np.isfinite(rows).all() or (ticks <= 0).any():
        raise ValueError("Missing or invalid active time")
    return {
        "visits": len(reward),
        "reward": float(reward.mean()),
        "late": float(late.mean()),
        "power": float(power.mean()),
        "events": int(events.sum()),
        "clear": int((events == 0).sum()),
        "seconds": float(ticks.sum() / 50),
        "active_reward": float(total.sum() / ticks.sum()),
        "events_per_minute": float(3000 * events.sum() / ticks.sum()),
    }


def summarize(values):
    if values.shape != (12, len(p.CASES), 2, 2, 8, len(p.FIELDS)) or not np.isfinite(values).all():
        raise ValueError("Expected paired visits on both hidden tasks")
    records, scores = [], {}
    for b in p.BODIES:
        by_case = {}
        for j, k in enumerate(p.CASES):
            rows = values[:, j, b]
            scores[b, k] = rows[..., 0].mean((1, 2))
            by_case[k] = {
                "mean": aggregate(rows),
                "delay": [aggregate(rows[:, d]) for d in range(2)],
                "blocks": scores[b, k].tolist(),
            }
        records.append(by_case)
    tests = statistics.family(
        {
            f"{b}-{ref}": statistics.effect(scores[b, p.CANDIDATE], scores[b, ref])
            for b, ref in product(p.BODIES, p.REFERENCES)
        }
    )
    return {
        "candidate": p.CANDIDATE,
        "bodies": records,
        "tests": tests,
        "passed": all(v["passed"] for v in tests.values()),
    }


def summary():
    seal = p.verify()
    values = np.stack([p.read(i, seal)["values"] for i in p.FITS])
    return summarize(values) | {"panel": seal, "source": p.SOURCE}


def name(k):
    return {
        "fit460": "Fit 460",
        "idle": "Zero",
        "safe": "Safety only",
        "parent": "Long Changing",
        "expert": "Privileged expert",
    }.get(k, k.title())


def results(study):
    def contrast(b, k):
        r = study["tests"][f"{b}-{k}"]
        decision = "Pass" if r["passed"] else "Fail"
        return (
            f"| {b} | {name(k)} | {r['gain']:+.5f} | [{r['low']:+.5f}, {r['high']:+.5f}] | "
            f"{r['positive']} / {r['negative']} | {r['adjusted']:.6f} | {decision} |"
        )

    def record(k, d, r):
        return (
            f"| {name(k)} | {d} | {r['reward']:+.4f} | {r['late']:+.4f} | {r['events']} | "
            f"{r['clear']} | {r['seconds']:.2f} | {r['events_per_minute']:.2f} | "
            f"{r['active_reward']:+.4f} | {r['power']:.4f} |"
        )

    decision = "passed all four comparisons" if study["passed"] else "did not pass all four comparisons"
    lines = [
        "# Two independently designed bodies",
        "",
        "[Registered criteria](blind-design.md) · [Frozen panel](blind/panel.json) · [Overview](README.md)",
        "",
        (
            f"**Lag {decision}.** The two tasks were hidden when the panel was frozen. "
            "Only the original CPU Lag file from each fit has a preselected transfer claim here. Other policies provide context for future experiments. The six [GPU refinements](device-design.md) are exploratory."
        ),
        "",
        "## Did the selected model beat both its parent and zero input?",
        "",
        (
            "The endpoint is mean reward over both delays including downtime. Positive changes favor Lag. "
            "The 12 blocks each combine a different training seed and eight new starts. "
            "Intervals use 20,000 paired block resamples. The one-sided sign test excludes ties and is adjusted across four tests."
        ),
        "",
        "| Body | Reference | Change | 95% interval | Wins / losses | Adjusted p | Rule |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        *(contrast(b, k) for b, k in product(p.BODIES, p.REFERENCES)),
    ]
    for b, cases in enumerate(study["bodies"]):
        lines.extend(
            [
                "",
                f"## Body {b}",
                "",
                (
                    "Each row covers 96 starts. Delay is in milliseconds. Late reward covers the last ten seconds. "
                    "Clear counts visits without a recorded event. Active seconds exclude recovery. "
                    "Rates and active reward use pooled active time. Power is the mean square of issued commands."
                ),
                "",
                "| Controller | Delay | Reward | Late | Events | Clear | Active seconds | Events/min | Active reward | Power |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                *(record(k, d, cases[k]["delay"][j]) for k in p.CASES for j, d in enumerate(p.DELAYS)),
            ]
        )
    lines.extend(
        [
            "",
            "## What was frozen?",
            "",
            f"Panel SHA-256 `{study['panel']}`. Source SHA-256 `{study['source']}`.",
            "",
            (
                "Each result links to the panel, source, starts, initial reading digests and complete issued command digests. "
                "The two scripted references have privileged information and receive the same motor delay. "
                "No script supplies policy inputs. Rank and Fit 460 hold each chosen vector for 80 ms. "
                "The other controllers can act every 40 ms."
            ),
            "",
            (
                "The task designer knew the study questions. Two such bodies do not establish broad transfer. "
                "These tests are now public. Future policy changes need a new hidden evaluation."
            ),
        ]
    )
    return "\n".join(lines) + "\n"
