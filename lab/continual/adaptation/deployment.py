"""Evaluate alternate live reward rules with identical frozen Original weights on new starts."""

import argparse
import json
from copy import copy
from functools import partial
from itertools import product
from typing import ClassVar

import numpy as np

from .. import latency_results, motion_check, screen
from ..attention import scale, transfer_confirm
from ..decisions import audit, audit_results
from . import evaluate, model, report, results, study, validate

TRAIN = evaluate.Protocol("replication", "original")
CACHE = study.CACHE / "deployment"
SOURCE = study.FOLDER / "data/deployment.json"
# The mapping describes inference, never the source of the weights.
RULES = {
    "original": "matched",
    "trained": "original",
    "prior": None,
    "ridge": "ridge",
    "window": "window",
    "ridge-window": "ridge-window",
    "slope": "slope",
    "ridge-slope": "ridge-slope",
    "window-slope": "window-slope",
}
NAMES = {
    "original": "Live",
    "trained": "As trained",
    "prior": "Prior alone",
    "ridge": "8 · low",
    "window": "8/16 · high",
    "ridge-window": "8/16 · low",
    "slope": "8 · high · slope",
    "ridge-slope": "8 · low · slope",
    "window-slope": "8/16 · high · slope",
}
TESTS = {"trained": (), "prior": ()}


def setting(key):
    recipe = model.CASES[RULES[key] or "matched"]
    method = "prior" if key == "prior" else "full-slope" if recipe.slope else "ridge"
    return method, recipe.ridge, *((16, 2) if recipe.window else (8, 0))


class Protocol(transfer_confirm.Protocol):
    def __post_init__(self):
        if (self.study, self.chosen) != ("deployment", "original"):
            raise ValueError("Expected the frozen Original control")

    allocation = (980, 160000, 16009)
    PRIMARY = tuple(RULES)
    gpu: ClassVar = {"original": TRAIN.gpu["original"]}
    CASES: ClassVar = {k: ("original/" + model.BASE, 4, "/".join(map(str, setting(k))), "radius-square") for k in RULES}


P = Protocol("deployment", "original")


def configure(net, key):
    """Change one frozen estimator's rule without changing the model or the motion context."""
    candidate = copy(net)
    candidate.variant, candidate.penalty, candidate.window, candidate.held = setting(key)
    candidate.reward_window = candidate.window + candidate.held
    return candidate


def controller(protocol, folder, init, case):
    net, digest = evaluate.controller(TRAIN, TRAIN.folder, init, "original")
    return configure(net, case), digest


def visit(jobs, resume):
    work = {(k, i, j): (P, CACHE, k, i, j, resume) for k, i in product(P.CASES, P.INITS) for j in P.seeds(i)}
    transfer_confirm.execute(partial(transfer_confirm.assess, loader=controller), work, jobs)


def settings():
    return {
        **evaluate.settings("decisions", TRAIN),
        "phase": "deployment",
        "seeds": [list(P.seeds(i)) for i in P.INITS],
        "observers": P.PRIMARY,
        "bodies": P.BODIES,
    }


def observe(init, body, resume):
    net, digest = evaluate.controller(TRAIN, TRAIN.folder, init, "original")
    observers = {k: configure(net, k) for k in P.CASES}
    factory = screen.body if body in screen.BODIES else motion_check.body
    return audit.measure_loaded(
        settings(), model.BASE, init, body, CACHE, observers, dict.fromkeys(observers, digest), resume, factory=factory
    )


def choices(jobs, resume):
    work = {(i, b): (i, b, resume) for _, i, b in audit.keys(settings())}
    transfer_confirm.execute(observe, work, jobs)


def collect():
    def read(name):
        return json.loads((CACHE / name).read_text())

    runs = [
        transfer_confirm.join(P, k, i, [read(f"{k}-{i}-{j}.json") for j in P.seeds(i)])
        for k, i in product(P.CASES, P.INITS)
    ]
    records = [read(f"audit-deployment/{m}-{i}-{b}.json") for m, i, b in audit.keys(settings())]
    doc = {**P.settings(), "runs": runs, "choices": {**settings(), "runs": records}}
    return json.loads(json.dumps(doc, allow_nan=False))


def measurements(doc):
    validate._check_settings(doc, P.settings())
    validate._check_settings(doc["choices"], settings())
    rows = latency_results.indexed(doc, protocol=P)
    trained = validate.fits(json.loads(TRAIN.source.read_text())["training"], p=TRAIN)
    files, drivers = {}, {}
    for (case, init), row in rows.items():
        required = trained["original", init]
        if row["sha256"] != required or tuple(row["recipe"]) != P.CASES[case]:
            raise ValueError("Every rule must use the same Original file and its designated settings")
        files[case + "-" + model.BASE, init] = required
        if case == "original":
            drivers[model.BASE, init] = row
        if case == "prior" and (
            any(x["ring"] != x["cross"] for x in row["goals"]) or any(x["score"] != x["cross"] for x in row["moving"])
        ):
            raise ValueError("Feedback changed the prior-only model")
    cfg, values = audit_results.measurements(doc["choices"], settings(), files, drivers)
    motion = values["motion_mse"]
    if not np.all(motion == motion[..., :1]):
        raise ValueError("The live scoring rule changed a movement forecast")
    return rows, (cfg, values)


def subset(observed, bodies):
    cfg, values = observed
    indices = [cfg["bodies"].index(b) for b in bodies]
    return {**cfg, "bodies": bodies}, {k: a.take(indices, axis=2) for k, a in values.items()}


def factors(costs, draws):
    lookup = {role: key for key, role in RULES.items()}
    return {
        name: results.estimate(
            np.mean([costs[lookup[a]]["by_fit"] - costs[lookup[b]]["by_fit"] for a, b in pairs], axis=0), draws
        )
        for name, pairs in results.factors()
    }


def summarize(doc):
    rows, observed = measurements(doc)
    draws = results.resample(P.INITS, P.allocation[2])
    fresh = results.decisions(subset(observed, screen.BODIES), draws, P)
    extra = results.decisions(subset(observed, tuple(b for b in P.BODIES if b not in screen.BODIES)), draws, P)
    return {
        "fresh": fresh,
        "extra": extra,
        "tests": results.criteria(fresh["contrasts"], TESTS),
        "effects": factors(fresh["scores"], draws),
        "driving": results.driving(rows, draws, P),
    }


def markdown(data):
    main, extra = data["fresh"], data["extra"]
    full = data["driving"]
    lines = [
        "# What does live adaptation buy with the same weights?",
        "",
        "These nine rules load the same twelve [Original files](replication.md).",
        "They see new starts 160000–160095. Live drives the common choices.",
        "All nine have identical movement error on those histories. Each then",
        "steers independently in the complete visits. No weight updates occur.",
        "",
        "High means a ridge penalty of 0.01 and low means 0.001. Slope",
        "calibrates how strongly the correction varies with the command.",
        "8/16 selects between histories with two completed outcomes. Live",
        "uses 8/16, low and slope. As trained uses eight, high and no slope.",
        "Prior alone drops both the varying correction and its intercept.",
        "",
        "## Missed reward on identical decisions",
        "",
        "Lower is better. On the seven main bodies there are 10,752 shared",
        "choices. On the four additional mechanisms there are 6,144. The",
        "two sets are kept separate. Intervals use 20,000 paired resamples",
        "of twelve training seeds. Wins count lower cost than Live.",
        "Only the two specified comparisons on the seven bodies receive",
        "a Holm-adjusted sign test. These intervals are unadjusted.",
        "",
        *report.header(
            "Rule", "Seven", "Change [95% interval]", "Wins", "Holm p", "Pass", "Four", "Change [95% interval]", "Wins"
        ),
    ]
    for key in RULES:
        main_cost, extra_cost = (d["scores"][key]["mean"]["menu_regret"] for d in (main, extra))
        a, b = (d["contrasts"].get((key, "original")) for d in (main, extra))
        test = data["tests"].get(key)
        lines.append(
            report.table(
                NAMES[key],
                f"{main_cost:.6f}",
                report.interval(a) if a else "—",
                f"{a['lower']}/12" if a else "—",
                f"{test['holm']:.5f}" if test else "—",
                report.yn(test["primary"]) if test else "—",
                f"{extra_cost:.6f}",
                report.interval(b) if b else "—",
                f"{b['lower']}/12" if b else "—",
            )
        )
    lines.extend(
        [
            "",
            "## Effects of changing one setting on these frozen files",
            "",
            "Average the change in cost over all four settings of the other",
            "two switches. Prior alone is outside this calculation.",
            "Negative means fewer missed rewards on the seven main bodies.",
            "",
            *report.header("Change", "Mean [95% interval]", "Lower cost", "Higher cost"),
        ]
    )
    for key, name in (("ridge", "Reduce the penalty"), ("window", "Use both histories"), ("slope", "Apply slope")):
        row = data["effects"][key]
        lines.append(report.table(name, report.interval(row), row["lower"], row["higher"]))
    lines.extend(
        [
            "",
            "## Cost change by body",
            "",
            "Each cell subtracts Live. The last column is the highest seven-body",
            "change when leaving out one of the seven bodies. The four additional",
            "mechanisms never enter that calculation.",
            "",
            *report.header("Rule", *(report.BODIES[k] for k in P.BODIES), "Worst omission"),
        ]
    )
    for key in P.PRIMARY[1:]:
        a, b = (d["contrasts"][key, "original"] for d in (main, extra))
        lines.append(
            report.table(
                NAMES[key],
                *(f"{v:+.6f}" for v in [*a["body"].values(), *b["body"].values(), max(a["omitting"].values())]),
            )
        )
    lines.extend(
        [
            "",
            "## Whole visits and response to feedback",
            "",
            "Higher reward is better. Ring and Moving give the benefit of",
            "correct feedback over the same goal scored with different feedback.",
            "Prior alone must have exactly zero benefit in every paired trial.",
            "Failures count ordinary planar crashes, cart falls and quad crashes",
            "on 96 starts each. A single visit can fail more than once.",
            "",
            *report.header("Rule", "Ordinary", "40 ms", "Ring benefit", "Moving benefit", "Reversal", "Failures"),
        ]
    )
    for key in RULES:
        scores, failures = full["scores"][key], full["failures"][key]
        lines.append(
            report.table(
                NAMES[key],
                *(f"{scores[m]:+.5f}" for m in ("main", "delayed", "feedback", "moving_benefit", "reversal")),
                " / ".join(str(failures[b]) for b in report.transfer_check.FAILURES),
            )
        )
    lines.extend(
        [
            "",
            "## Driving changes from Live",
            "",
            "A protected loss needs ten of twelve fits worse and a negative",
            "average. Any increase in ordinary crashes or falls is listed.",
            "The visit check also requires positive mean reward gains at both",
            "timings with ten wins each. This diagnostic selects no files.",
            "",
            *report.header(
                "Rule",
                "Ordinary [95% interval] (wins)",
                "40 ms [95% interval] (wins)",
                "Protected losses",
                "More failures",
                "Visit pass",
            ),
        ]
    )
    for key in P.PRIMARY[1:]:
        contrast = full["contrasts"][key, "original"]
        check = full["checks"][key, "original"]
        lines.append(
            report.table(
                NAMES[key],
                *(
                    f"{report.interval(contrast[m], 'gain', 5)} ({contrast[m]['positive']})"
                    for m in ("main", "delayed")
                ),
                *(", ".join(report.name_field(k) for k in check[name]) or "—" for name in ("losses", "increased")),
                report.yn(check["promote"]),
            )
        )
    return [
        *lines,
        "",
        "[Frozen comparison design](deployment-protocol.md) · [Bodies and goals](deployment-transfer.md)",
        "· [All measured choices and visits](data/deployment.json) · [Function swaps](swaps.md)",
        "",
        report.LINKS,
    ]


def publish(rebuild=False, check=False):
    doc = collect() if rebuild else json.loads(SOURCE.read_text())
    data = summarize(doc)
    pages = {
        "deployment": markdown(data),
        "deployment-transfer": report.body_page(data, followup="deployment", names=NAMES, column="Rule"),
    }
    if rebuild:
        if check:
            if doc != json.loads(SOURCE.read_text()):
                raise ValueError("Frozen visits or choices changed")
        else:
            scale.save_json(SOURCE, doc)
    for name, lines in pages.items():
        path = study.FOLDER / (name + ".md")
        content = "\n".join(lines) + "\n"
        if check:
            if path.read_text() != content:
                raise ValueError(f"Different {name} report")
        else:
            path.write_text(content)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("visit", "choices", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.phase == "report":
        publish(args.collect, args.check)
    else:
        if args.collect or args.check:
            parser.error("Use report for collection and verification")
        CACHE.mkdir(parents=True, exist_ok=True)
        study.records(TRAIN.folder, ["original"], P.INITS)
        (choices if args.phase == "choices" else visit)(args.jobs, args.resume)
