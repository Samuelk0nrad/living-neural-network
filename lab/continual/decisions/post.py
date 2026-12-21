"""Repeat goal learning from a fixed physics checkpoint, with strict paired validation."""

import json
import re
from itertools import product

import numpy as np

from .. import file_trials
from .. import latency_results as paired
from ..attention import confirm_results, motion, scale, scale_choice
from . import additional, audit, data, stage_results, stages, study


class Protocol(stages.Protocol):
    """Each follow-up sets its own name, roles and observers."""

    @property
    def gpu(self):
        method, model = study.CASES[self.chosen]
        return {**super().gpu, **{k: (f"{k}-{method}", model, "adaptive") for k in self.roles}}

    @property
    def previous(self):
        return stages.Protocol(self.study, self.chosen, self.eligible)

    def settings(self):
        return {**super().settings(), "study": self.phase, "new_visits": self.roles, "parent": "world"}


def train(p, folder, resume, options):
    study.gpu()
    method, model = study.CASES[p.chosen]
    for i in p.INITS:
        examples, digest = data.prepare(i)
        plan = stages.split(data.schedule(i))[1]
        prior = motion.checkpoint(folder / "world", model, i)
        stages.physics_check(scale.load(prior, model, "fixed8"), i, model)
        meta = stages.metadata("physics", method, stages.fingerprint(plan), file_trials.fingerprint(prior))
        for role in p.roles:
            print(f"{role} {i} ({method})", flush=True)
            stages.fit_phase(
                i,
                model,
                folder / role,
                examples,
                plan,
                digest,
                {**meta, "data_seed": i, **options(role, examples, plan)},
                prior=prior,
                resume=resume,
            )
        del examples


def validate(raw, staged, base, p, training, folder):
    """Check weights, data and training order against Physics first."""
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(p.settings())).items()):
        raise ValueError("Unexpected post-training settings")
    stage_results.validate(staged, base, p.previous, folder)
    if folder is not None and training(p, folder) != raw["training"]:
        raise ValueError("Post-training records differ from local training")
    scale_choice.costs(raw, [r["time"] for r in raw["training"]])
    prior = {r["init"]: r for r in staged["training"] if r["role"] == "physics"}
    seen = {r["sha256"] for r in [*base["training"], *staged["training"]]}
    for (role, i), fit, row in zip(product(p.roles, p.INITS), raw["training"], raw["runs"], strict=True):
        scale.verify_row(fit, i, p.gpu[role][1], updates=stages.HALF)
        if (
            fit["role"] != role
            or any(fit.get(k) != prior[i][k] for k in ("data", "data_seed", "method", "schedule", "parent", "phase"))
            or fit["sha256"] in seen
            or not re.fullmatch("[0-9a-f]{64}", fit["sha256"])
            or (row["case"], row["init"], tuple(row["recipe"]), row["sha256"])
            != (role, i, p.CASES[role], fit["sha256"])
        ):
            raise ValueError("Expected matched parent, example order and distinct treatments")
        seen.add(fit["sha256"])
        if folder is not None:
            confirm_results._verify_visits(p, folder, role, i, row)
    return paired.indexed({**raw, "runs": [*base["runs"], *staged["runs"], *raw["runs"]]}, protocol=p)


def observations(raw, staged, base, p, records, before, baseline, folder=None):
    previous = additional.observations("stages", staged, base, p.previous, before, baseline)
    obs = additional.observations(
        p.phase, {"training": [*staged["training"], *raw["training"]]}, base, p, records, baseline, folder
    )
    for name in set(p.observers).intersection(p.previous.observers) - {"original", "candidate"}:
        for k in audit.SCORES:
            a, b = (x[1][k][..., x[0]["observers"].index(name)] for x in (previous, obs))
            np.testing.assert_array_equal(a, b, err_msg=f"Different {stages.LABELS[name]} decisions")
    return obs
