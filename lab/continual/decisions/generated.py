"""Separate choice quality on new procedural worlds from transfer to different bodies."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import file_trials
from ..attention import command_results, command_study, motion, scale, transfer_confirm
from ..attention.scale_choice import table
from . import confirm, stage_results, stages, study

SOURCE = study.FOLDER / "data/generated.json"
CASES = ("world", "physics", "restart", "cold", "physicszero", "candidate", "zero", "control", "fixed8", "adaptive")


def seed(init):
    return 112000 + init - stages.Protocol.allocation[0]


def measure(p, folder, case, init, resume):
    if case == "world":
        model = p.gpu["candidate"][1]
        path = motion.checkpoint(folder / case, model, init)
        net, weights = scale.load(path, model, "adaptive"), file_trials.fingerprint(path)
    else:
        net, weights = transfer_confirm.controller(p, folder, init, case)
    cache = folder / "generated" / f"{case}-{init}.json"
    identity = {"case": case, "init": init, "sha256": weights}
    if resume and cache.is_file():
        row = json.loads(cache.read_text())
        if row.get("seed") != seed(init) or any(row.get(k) != v for k, v in identity.items()):
            raise ValueError("Changed weights or world seed")
        return row
    row = {**identity, **command_study.collect(net, init, world_seed=seed(init))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    scale.save_json(cache, row)
    return row


def generate(p, folder, output, jobs, resume):
    keys = list(product(CASES, p.INITS))
    work = {(k, i): (p, folder, k, i, resume) for k, i in keys}
    rows = transfer_confirm.execute(measure, work, jobs)
    settings = {**command_study.settings(CASES), "inits": p.INITS, "chosen": p.chosen}
    output.parent.mkdir(exist_ok=True, parents=True)
    scale.save_json(output, {**settings, "runs": [rows[key] for key in keys]})


def validate(raw, p, base, extra, folder=None):
    if raw.get("chosen") != p.chosen:
        raise ValueError("Different staged experiment")
    reference = [r for r in [*base["runs"], *extra["runs"]] if r["case"] in CASES]
    reference.extend({**r, "case": "world"} for r in extra["training"] if r["role"] == "world")
    if folder:
        for record in raw["runs"]:
            path = folder / "generated" / f"{record['case']}-{record['init']}.json"
            if json.loads(path.read_text()) != record:
                raise ValueError("Different generated-world measurements")
    return command_results.validate(
        raw, CASES, reference, ("case", "init", "sha256"), same_motion=False, inits=p.INITS, seed=seed
    )


def report(d, summary):
    labels = {**summary["labels"], "world": stages.LABELS["world"]}

    def score(key, measure="menu_regret", **where):
        return command_results.scores(d, key, measure, **where)

    lines = [
        "# What transferred to other generated worlds?",
        "",
        "**12,288 physical situations per model, each scored four ways.**",
        "These are new instances of the four training families. The",
        "[separate body test](fresh-decisions.md) asks a different question.",
        "The test crossed histories of 32 and 128 commands, random actions",
        "or actions held four times, 0 and 40 ms motor delays, two goals and",
        "two ways of presenting each goal. Use both 19 and 21 options.",
        "",
        "Each goal was either reached earlier in the history or sampled",
        "independently. The network received previous rewards. We presented",
        "the same measurements both directly and translated relative to",
        "the target. A change of coordinates leaves movement and reward",
        "labels untouched. The four views share the same underlying state.",
        "",
        "## Consequences, reward differences and choices",
        "",
        "Movement and reward errors compare effects relative to zero drive.",
        "The errors are root mean squared within a fit, then averaged across",
        "twelve fits. Best includes ties. Rank compares pairs of nonzero",
        "commands. Reward missed compares the model's pick with the best",
        "mean reward available over 160 ms. Smaller is better for errors",
        "and missed reward. No goal labels trained the first row.",
        "",
        table("Observer", "Movement error", "Reward gap error", "Best", "Rank", "Reward missed"),
        table("---", *(["---:"] * 5)),
    ]
    for key in CASES:
        lines.append(
            table(
                labels[key],
                f"{score(key, 'motion_rmse').mean():.6f}",
                f"{score(key, 'reward_rmse').mean():.6f}",
                f"{score(key, 'best_rate').mean():.2%}",
                f"{score(key, 'rank_nonzero').mean():.2%}",
                f"{score(key).mean():.6f}",
            )
        )
    lines += [
        "",
        f"Predicting the same movement for every action gives {score('world', 'motion_null_rmse').mean():.6f} error.",
        f"Predicting the same reward gives {score('world', 'reward_null_rmse').mean():.6f} error.",
        f"Choosing uniformly at random costs {score('world', 'random_regret').mean():.6f} reward on average.",
        "",
        "## Which changes reduced missed reward?",
        "",
        "Negative means the first model did better. Fits count the twelve",
        "paired training runs. Intervals use 20,000 resamples of whole fits.",
        "The final columns separate random histories from held commands",
        "and original coordinates from those relative to the goal.",
        "",
        table("Model", "Reference", "Change", "95% interval", "Lower fits", "Random", "Held", "Original", "Relative"),
        table("---", "---", *(["---:"] * 7)),
    ]
    draws = np.random.default_rng(8118).integers(12, size=(20000, 12))
    for key, ref in (
        ("candidate", "control"),
        ("candidate", "zero"),
        ("zero", "control"),
        ("physics", "restart"),
        ("physics", "candidate"),
        ("physics", "cold"),
        ("physics", "physicszero"),
    ):
        diff = score(key) - score(ref)
        low, high = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        changes = [
            (score(key, **f) - score(ref, **f)).mean()
            for f in (
                {"history": "uniform"},
                {"history": "held4"},
                {"coordinates": "original"},
                {"coordinates": "centered"},
            )
        ]
        lines.append(
            table(
                labels[key],
                labels[ref],
                f"{diff.mean():+.6f}",
                f"[{low:+.6f}, {high:+.6f}]",
                int(sum(diff < 0)),
                *[f"{v:+.6f}" for v in changes],
            )
        )
    lines += [
        "",
        "These diagnostics cannot select a method or change the default.",
        "[Protocol](stages-protocol.md) · [Raw cells](data/generated.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "report"))
    parser.add_argument("--folder", type=Path, default=stages.FOLDER)
    parser.add_argument("--output", type=Path, default=study.CACHE / "generated.json")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    protocol = stages.nominated()
    if args.phase == "run":
        generate(protocol, args.folder, args.output, args.jobs, args.resume)
    else:
        measure_data, base, extra = (json.loads(f.read_text()) for f in (SOURCE, confirm.SOURCE, stages.SOURCE))
        summary = stage_results.summarize(extra, base, protocol)
        content = report(validate(measure_data, protocol, base, extra, args.verify), summary)
        path = study.FOLDER / "generated.md"
        if args.check:
            if path.read_text() != content:
                raise SystemExit("Regenerate " + path.name)
        else:
            path.write_text(content)
        print(content.splitlines()[2])
