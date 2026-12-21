"""Exercise the independent scoring path using fabricated scores, never the reserved simulator."""

import hashlib
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lab.continual import motor_switch, ring
from lab.continual.attention import (
    confirm_results,
    dashboard,
    density,
    learning,
    scale,
    trust,
    volume,
)
from lab.continual.attention import transfer_confirm as confirm


def fake(protocol, folder=None):
    training = []
    runs = []
    keys = {}
    for role, init in product((*protocol.gpu, "cpu"), protocol.INITS):
        digest = hashlib.sha256(f"{role}-{init}".encode()).hexdigest()
        keys[role, init] = digest
        row = {"role": role, "init": init, "sha256": digest, "updates": 8192, "case": "cpu", "parameters": 4058}
        if role != "cpu":
            model = protocol.gpu[role][1]
            data = keys["candidate", init] if protocol.chosen.startswith("repeat-") else digest
            if protocol.study == "density" and protocol.chosen.startswith("standard-"):
                data = keys["candidate", init]
            if protocol.study == "density" and role == "candidate":
                count = density.PARAMETERS[model]
                row["powers"] = [0.75]
            else:
                count = scale.dimensions(model)[2]
            row.update(case=model, parameters=count, data=data, losses=[1.0] * 8)
            if protocol.study in learning.GRID:
                row.update(learning.options(protocol.gpu[role][0]))
                if protocol.study == "width":
                    row["data"] = keys["candidate", init]
                elif role == "candidate":
                    row["original_data"] = hashlib.sha256(f"control-{init}".encode()).hexdigest()
            if protocol.study == "volume":
                variant = protocol.gpu[role][0]
                prefix = (
                    data
                    if protocol.chosen.startswith("repeat-")
                    else hashlib.sha256(f"control-{init}".encode()).hexdigest()
                )
                row.update(prefix=prefix, schedule=volume.spec(variant + "-" + model)[2])
        training.append(row)
    for k, i in product(protocol.CASES, protocol.INITS):
        chunks = []
        for j in protocol.seeds(i):
            score = 0.1 if k == "candidate" else 0
            key = "cpu" if k in trust.REFERENCE else k
            row = {"case": k, "init": i, "recipe": protocol.CASES[k], "sha256": keys.get((key, i)), "seed": j}
            for timing in protocol.conditions(k):
                row[timing] = [
                    {
                        "body": b,
                        "seed": j,
                        "mean": score,
                        "early": score,
                        "late": score,
                        "crashes": 0,
                        "proposals": 0 if k == "neutral" else 5000,
                        "decisions": 200 if k == "neutral" else 250,
                    }
                    for b in protocol.BODIES
                ]
            if k in protocol.PRIMARY:
                row["goals"] = [
                    {"family": f, "seed": j, "center": 0, "ring": 0, "cross": 0, "reversal": 0} for f in ring.FAMILIES
                ]
                row["switches"] = [
                    {"body": b, "seed": j, "early": 0, "late": 0, "steady_early": score, "steady_late": score}
                    for b in motor_switch.BODIES
                ]
                row["moving"] = [{"seed": j, "score": 0, "cross": 0}]
            chunks.append(row)
            if folder is not None:
                (folder / f"{k}-{i}-{j}.json").write_text(json.dumps(row))
        runs.append(confirm.join(protocol, k, i, chunks))
    return json.loads(json.dumps({**protocol.settings(), "training": training, "runs": runs}))


class TestConfirm(TestCase):
    def test_explicit_verification_rejoins_every_start_and_role(self):
        p = confirm.Protocol("scale", "small-signed/adaptive")
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            raw = fake(p, folder)
            with patch.object(confirm, "training", return_value=raw["training"]):
                confirm_results.validate(raw, p, folder)
                init = p.INITS[-1]
                seed = p.seeds(init)[-1]
                for case, key in (
                    ("candidate", "moving"),
                    ("fixed8", "seed"),
                    ("adaptive", "case"),
                    ("neutral", "trials"),
                ):
                    path = folder / f"{case}-{init}-{seed}.json"
                    original = path.read_text()
                    chunk = json.loads(original)
                    if key == "moving":
                        chunk[key][0]["score"] = -0.75
                    elif key == "trials":
                        del chunk[key]
                    else:
                        chunk[key] = seed - 1 if key == "seed" else "fixed8"
                    path.write_text(json.dumps(chunk))
                    with self.subTest(case=case, changed=key), self.assertRaises(ValueError):
                        confirm_results.validate(raw, p, folder)
                    path.write_text(original)
                (folder / f"neutral-{init}-{seed}.json").unlink()
                with self.assertRaises(FileNotFoundError):
                    confirm_results.validate(raw, p, folder)
                confirm_results.validate(raw, p)

    def test_reserved_starts_and_preexisting_baseline(self):
        for study, case in (
            ("scale", "replay-original/adaptive"),
            ("physics", "unchanged-signed"),
            ("volume", "base-small-signed"),
            ("volume", "expand-largest-signed"),
            ("width", "base-large-attention"),
            ("twins", "source-contrast-largest-signed"),
            ("other", "bad"),
        ):
            with self.assertRaises(ValueError):
                confirm.Protocol(study, case)
        for study, case in (
            ("scale", "large-original/fixed8"),
            ("physics", "response-signed"),
            ("volume", "expand-small-original"),
            ("width", "root-largest-signed"),
            ("twins", "opposite-contrast-small-original"),
        ):
            p = confirm.Protocol(study, case)
            first, start, _ = confirm.RESERVED[study]
            self.assertEqual(p.INITS, tuple(range(first, first + 12)))
            self.assertEqual([j for i in p.INITS for j in p.seeds(i)], list(range(start, start + 96)))
            with self.assertRaises(ValueError):
                p.seeds(first - 1)

    def test_confirm_matched_step_and_label_changes(self):
        for study, key in (("width", "root-medium-signed"), ("twins", "source-labels-large-attention")):
            p = confirm.Protocol(study, key)
            data = fake(p)
            result = confirm_results.summarize(data, p)
            self.assertTrue(result["decision"]["promote"])
            self.assertIn("learning-protocol.md", confirm_results.report(result, p))
            self.assertEqual(p.gpu["candidate"][1:], p.gpu["control"][1:])
            data["training"][12]["data"] = "9" * 64
            with self.assertRaises(ValueError):
                confirm_results.validate(data, p)
            data = fake(p)
            data["training"][0]["twins"] = "other"
            with self.assertRaises(ValueError):
                confirm_results.validate(data, p)

    def test_all_references_and_interventions(self):
        p = confirm.Protocol("physics", "all-attention")
        data = fake(p)
        result = confirm_results.summarize(data, p)
        plot = dashboard.confirmation(data, p)
        self.assertEqual(plot["starts"], 96)
        self.assertEqual(set(plot["rows"]), set(p.PRIMARY))
        for case in p.PRIMARY:
            row = plot["rows"][case]
            self.assertEqual(len(row["pairs"]), 2)
            for timing in row["pairs"]:
                self.assertEqual(len(timing), 12)
                self.assertAlmostEqual(timing[0], 0.1 if case == "candidate" else 0)
            self.assertEqual(row["failures"], [[0] * 3, [0] * 3])
        self.assertEqual(set(result["checks"]), {"fixed8", "adaptive", "control"})
        self.assertTrue(result["decision"]["promote"])
        self.assertIn("12/12", confirm_results.report(result, p))
        diff = result["comparisons"]["control"]["main"]
        self.assertEqual((diff["wins"], diff["n"]), (672, 672))
        # One ordinary failure or one consistent loss can block an otherwise clear win.
        target = next(t for t in data["runs"][0]["trials"] if t["body"] == "quad")
        target["crashes"] = 1
        for row in data["runs"]:
            if row["case"] == "control":
                for t in row["moving"]:
                    t["score"] = 0.25
        result = confirm_results.summarize(data, p)
        self.assertFalse(result["decision"]["promote"])
        self.assertEqual(result["decision"]["increased"], ["quad"])
        self.assertIn("moving", result["checks"]["control"]["losses"])
        self.assertNotIn("moving", result["checks"]["fixed8"]["losses"])

    def test_timing_and_identity_checks(self):
        p = confirm.Protocol("scale", "small-signed/adaptive")
        data = fake(p)
        for d, k, new in (
            (data, "chosen", "fresh-original/fixed8"),
            (data, "resampling", 7316),
            (data["runs"][0], "sha256", "1" * 64),
            (data["training"][0], "updates", 0),
            (data["runs"][1]["delayed"][0], "seed", 42000),
            (data["runs"][0]["change"][0], "early", 0.0),
            (data["runs"][2]["switches"][0], "steady_late", 0.0),
        ):
            old = d[k]
            d[k] = new
            with self.assertRaises(ValueError):
                confirm_results.validate(data, p)
            d[k] = old
        self.assertTrue(confirm_results.summarize(data, p)["decision"]["promote"])

    def test_repeated_worlds_and_control_share_the_same_data(self):
        p = confirm.Protocol("volume", "repeat-large-original")
        raw = fake(p)
        confirm_results.validate(raw, p)
        extra = confirm.Protocol("volume", "expand-large-original")
        large = fake(extra)
        confirm_results.validate(large, extra)
        large["training"][0]["prefix"] = "b" * 64
        with self.assertRaises(ValueError):
            confirm_results.validate(large, extra)
        raw["training"][12]["data"] = "a" * 64
        with self.assertRaises(ValueError):
            confirm_results.validate(raw, p)

    def test_density_power_and_matching_sets_are_mandatory(self):
        for style in ["standard", "expanded"]:
            p = confirm.Protocol("density", style + "-scalar-signed")
            data = fake(p)
            summary = confirm_results.summarize(data, p)
            self.assertIn("4,074 weights", confirm_results.report(summary, p))
            data["training"][0]["powers"] = []
            with self.assertRaises(ValueError):
                confirm_results.validate(data, p)
