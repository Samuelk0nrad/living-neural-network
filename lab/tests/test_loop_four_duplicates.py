"""Portable checks of the public queue design and synthetic result subsets."""

import hashlib
import json
import unittest
from collections import Counter
from copy import deepcopy
from io import BytesIO

import numpy as np

from lab.continual.loop import cold_scan
from lab.continual.loop import four_duplicates as duplicates
from lab.continual.loop.four_device import study_plan


def _jobs():
    # One stand-in digest per different parent. No checkpoint or cache needed.
    jobs = {}
    for _, key, parent, study in study_plan.assignments():
        digest = hashlib.sha256(parent.encode()).hexdigest()
        jobs[key] = {"parent_sha256": digest, "parent": digest + ".npz", "study": study}
    return jobs


def _weights(step):
    arrays = {k: np.ones(2, np.float32) for k in duplicates.PARAMETERS}
    return {**arrays, "meta": np.array(json.dumps({"step": step}))}


def _act(name, arm, flight):
    return {
        "protocol": {"seed": 2320001},
        "by_family": {"arm": {name: {"mean": arm}}, "flight": {name: {"mean": flight}}},
    }


def _panel(names, lesson, rewards):
    meta = {
        "models": names,
        "weights": [str(i) * 64 for i in range(len(names))],
        "channels": [12, 38],
        "modes": ["own"],
        "metrics": list(cold_scan.METRICS),
        "batch": 3,
        "seed": 2534500,
        "pack": 1,
        "seconds": 20,
    }
    values = np.zeros((len(names), 2, 1, 3, len(cold_scan.METRICS)), np.float32)
    values[names.index(lesson), 1, 0, :, 0] = rewards
    return {"panel": np.array(json.dumps(meta)), "values": values, "wiring": np.zeros((3, 2), bool)}


class FourDuplicates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = _jobs()

    def test_every_planned_repeat_in_queue_order(self):
        expected = {(k, r["name"]): (k, r["name"]) for k, j in self.jobs.items() for r in j["study"]["lessons"]}
        for fit in range(1241, 1249):
            for lesson in ("plain", "label"):
                for src, dst in (("hard", "volume"), ("twin", "precision"), ("pair", "delayed")):
                    expected[f"{dst}-{fit}", lesson] = f"{src}-{fit}", lesson
                if fit <= 1244:
                    expected[f"slim-{fit}", lesson] = f"flight-{fit}", lesson
            for dst, lesson in (("response", "label"), ("prior", "skip"), ("extra", "skip")):
                expected[f"{dst}-{fit}", lesson] = f"hard-{fit}", "label"
            if fit <= 1244:
                expected[f"search-{fit}", "plain"] = f"twin-{fit}", "plain"
        actual = duplicates.groups(self.jobs.items())
        self.assertEqual(list(actual.items()), list(expected.items()))
        self.assertEqual(Counter(Counter(actual.values()).values()), {1: 820, 2: 44, 3: 4, 5: 8})
        report = duplicates.report(self.jobs)
        self.assertEqual((report["slots"], report["nominal"], report["repeated_controls"]), (960, 876, 84))
        self.assertEqual(report["repeated_groups"], 56)
        self.assertEqual(len(report["repeats"]), 84)
        for kind in ("weights", "act", "launches"):
            self.assertEqual(report[kind], {"available": 0, "nominal": 0, "compared": 0, "different": 0, "checks": []})

    def test_canonical_is_first_even_for_renamed_control_or_reordered_lesson(self):
        keys = ["prior-1241", "hard-1241", "extra-1241"]
        rows = [dict(key=k, **self.jobs[k]) for k in keys]
        original = deepcopy(rows)
        result = duplicates.groups(rows)
        self.assertEqual(result["hard-1241", "label"], ("prior-1241", "skip"))
        self.assertEqual(result["extra-1241", "skip"], ("prior-1241", "skip"))
        self.assertEqual(rows, original)
        changed = deepcopy(self.jobs["hard-1241"])
        changed["study"]["lessons"].reverse()
        changed["study"]["lessons"][0]["name"] = "new"
        self.assertEqual(
            duplicates.groups([("z", self.jobs["hard-1241"]), ("a", changed)])["a", "new"], ("z", "rattle")
        )

    def test_keep_lineage_draw_order_and_active_paths_distinct(self):
        base = self.jobs["hard-1241"]
        variants = []
        for change in (
            {"seed": 5810001},
            {"steps": 48},
            {"windows": [1] * 6},
            {"held_ticks": [1, 4]},
            {"shapes": base["study"]["shapes"][::-1]},
            {"coached": [True] * 6},
        ):
            variants.append({**base, "study": {**base["study"], **change}})
        variants.append({**self.jobs["joint-1241"], "study": base["study"]})
        for job in variants:
            with self.subTest(job=job):
                result = duplicates.groups({"a": base, "b": job})
                self.assertEqual(result["b", "plain"], ("b", "plain"))
        active = deepcopy(self.jobs["prior-1241"])
        active["study"]["lessons"][0]["scale"] = 0.1
        self.assertEqual(duplicates.groups({"a": base, "b": active})["b", "skip"], ("b", "skip"))
        result = duplicates.groups(self.jobs)
        self.assertEqual(result["search-1241", "label"], ("search-1241", "label"))

    def test_reject_ambiguous_jobs(self):
        job = self.jobs["hard-1241"]
        bad = deepcopy(job)
        bad["study"]["lessons"].append({"name": "plain"})
        for jobs in ([job], [("a", job), ("a", job)], {"a": bad}, {"a": {**job, "parent": "../x.npz"}}):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                duplicates.groups(jobs)

    def test_independent_subsets_exact_weights_family_and_individual_launches(self):
        keys = ["hard-1241", "response-1241", "prior-1241", "extra-1241", "volume-1241"]
        jobs = {k: self.jobs[k] for k in keys}
        weights = {("response-1241", "label"): _weights(3072), ("prior-1241", "skip"): _weights(4096)}
        weights["extra-1241", "skip"] = _weights(5120)
        weights["extra-1241", "skip"]["read.bias"][1] += np.finfo(np.float32).eps
        act = {"extra-1241": _act("skip", 0.5, 0.25), "hard-1241": _act("label", 0.25, 0.5)}
        # Swapped rewards leave both aggregate means unchanged. Compare by
        # lesson name and launch index, never by model position or mean alone.
        launches = {
            "volume-1241": _panel(["plain", "label"], "label", [1, 0, -1]),
            "prior-1241": _panel(["skip", "predict"], "skip", [-1, 0, 1]),
        }
        data = duplicates.report(jobs, weights=weights, act=act, launches=launches)
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        w = data["weights"]
        self.assertEqual((w["available"], w["nominal"], w["compared"], w["different"]), (3, 1, 2, 1))
        same, diff = w["checks"]
        self.assertEqual(same["canonical"], ["hard-1241", "label"])
        self.assertEqual(same["reference"], ["response-1241", "label"])
        self.assertEqual(same["differences"], {})
        self.assertEqual(diff["differences"], {"read.bias": float(np.finfo(np.float32).eps)})
        self.assertEqual(data["act"]["checks"][0]["differences"], {"arm": 0.25, "flight": -0.25})
        self.assertEqual(data["launches"]["compared"], 1)
        self.assertEqual(
            data["launches"]["checks"][0]["differences"],
            {"38/own": {"indices": [0, 2], "max_abs": {"reward": 2.0}}},
        )

    def test_control_archives_can_differ_with_equal_parameters(self):
        jobs = {k: self.jobs[k] for k in ("hard-1241", "extra-1241")}
        weights = {}
        for key, name, step in (("hard-1241", "label", 3072), ("extra-1241", "skip", 5120)):
            buf = BytesIO()
            np.savez_compressed(buf, **_weights(step))
            buf.seek(0)
            weights[key, name] = self.enterContext(np.load(buf, allow_pickle=False))
        result = duplicates.report(jobs, weights=weights)["weights"]
        self.assertEqual((result["compared"], result["different"]), (1, 0))

    def test_reject_unpaired_or_damaged_observations(self):
        jobs = {k: self.jobs[k] for k in ("hard-1241", "volume-1241")}
        act = {k: _act("plain", 0.5, 0.25) for k in jobs}
        panels = {k: _panel(["plain"], "plain", [0, 0, 0]) for k in jobs}
        weights = {(k, "plain"): _weights(3072) for k in jobs}
        data = duplicates.report(jobs, weights=weights, act=act, launches=panels)
        for kind in ("weights", "act", "launches"):
            self.assertEqual((data[kind]["compared"], data[kind]["different"]), (1, 0))
        panels["volume-1241"]["wiring"][2, 1] = True
        act["hard-1241"]["protocol"]["seed"] += 1
        weights["volume-1241", "plain"]["mix.bias"][0] = np.nan
        incomplete = _act("plain", 0.1, 0.2)
        incomplete["by_family"]["arm"]["label"] = {"mean": 0.3}
        missing = {**weights, ("volume-1241", "plain"): {"meta": "missing parameters"}}
        for inputs in (
            {"weights": weights},
            {"weights": missing},
            {"launches": panels},
            {"act": act},
            {"act": {"unknown": _act("plain", 0, 0)}},
            {"act": {"hard-1241": _act("plain", None, 0)}},
            {"act": {"hard-1241": incomplete}},
        ):
            with self.subTest(inputs=inputs.keys()), self.assertRaises(ValueError):
                duplicates.report(jobs, **inputs)


if __name__ == "__main__":
    unittest.main()
