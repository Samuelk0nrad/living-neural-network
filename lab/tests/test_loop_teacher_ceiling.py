"""Small public simulation and offline checks for the five-second lookahead diagnostic."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab.continual.loop import teacher_ceiling as study


def _example():
    rows = {}
    for case in study.CASES:
        start = 125 if case == "online" else 16 if case == "online16" else 0
        count = start + (125 - start + 3) // 4
        rows[case] = {
            "contacts": [],
            "flags": "f" * 250,
            "rewards": [1.0] * 125,
            "commands": [[0.0] * 4 for _ in range(count)],
        }
    visits = [{"index": 0, "delay_ms": 40, "motors": [1, 4, -2, 3], "trials": rows}]
    return {"protocol": study._protocol(), "draws_sha256": "b" * 64, "visits": visits}


class TeacherArchive(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(study, "BATCH", 1))

    def test_contact_and_settling(self):
        row = _example()["visits"][0]["trials"]["zero"]
        row["flags"] = "0" * 50 + "f" * 200
        metrics = study._metrics(row)
        self.assertTrue(metrics["sustained"])
        self.assertFalse(metrics["streak_5s"])
        self.assertEqual(metrics["score"], 1)
        self.assertEqual(metrics["stable_s"], 4)
        row.update(contacts=[249], flags=row["flags"][:-1])
        row["rewards"][-1] = 0.0
        study._check_trial(row, "zero")
        metrics = study._metrics(row)
        self.assertFalse(metrics["clear_5s"])
        self.assertEqual(metrics["first_s"], 5)
        self.assertEqual(metrics["longest_s"], 3.98)
        self.assertEqual(metrics["score"], 199 / 200)
        self.assertFalse(metrics["sustained"])
        row.update(contacts=[0, 100], flags="", rewards=[-1.0] * 125)
        row["rewards"][-1] = 1.0
        study._check_trial(row, "zero")
        metrics = study._metrics(row)
        self.assertEqual(metrics["stable_s"], 0)
        self.assertEqual(metrics["first_s"], 0.02)
        self.assertEqual(metrics["contacts"], 2)
        self.assertAlmostEqual(metrics["reward"], -123 / 125)
        row["rewards"][25] = 0.0  # last downtime tick and the first active tick
        study._check_trial(row, "zero")
        row["rewards"][24] = 0.0
        with self.assertRaisesRegex(ValueError, "downtime"):
            study._check_trial(row, "zero")

    def test_inventory_and_interventions(self):
        bad = [
            ("h16", "flags", "f" * 249),
            ("h8", "contacts", [0, 10]),
            ("tied", "flags", "g" * 250),
            ("online", "rewards", [True] * 125),
            ("zero", "commands", [[0.1] * 4] * 32),
            ("tied", "commands", [[0.2] * 4] * 32),
            ("rotated", "commands", [[0.3] * 4] * 32),
            ("online16", "commands", [[0.4] * 4] * 44),
            ("online16", "rewards", [0.0] * 125),
            ("online16", "flags", "0" * 250),
        ]
        for case, key, value in bad:
            data = _example()
            data["visits"][0]["trials"][case][key] = value
            with self.subTest(case=case, key=key), self.assertRaises(ValueError):
                study._check(data)
        for key, value in (("index", False), ("delay_ms", 20), ("motors", [1, -1, 2, 3]), ("trials", {})):
            data = _example()
            data["visits"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                study._check(data)

    def test_offline_roundtrip_and_digest(self):
        data = _example()
        with tempfile.TemporaryDirectory() as folder, patch.object(study, "_collect", return_value=data) as collect:
            self.assertEqual(study.write(folder), data)
            with self.assertRaises(FileExistsError):
                study.write(folder)
            self.assertEqual(study.validate(folder), data)
            collect.assert_called_once()
            self.assertEqual(study.replay(folder), data)
            stats = study.summary(data)
            self.assertEqual(set(stats["cells"]), {"all", "mixed", "40 ms", "mixed, 40 ms"})
            self.assertEqual(stats["cells"]["all"]["h16"]["sustained"], 1)
            self.assertIn(stats["sha256"], study.results(stats))
            path = Path(folder) / study.FILE
            doc = json.loads(gzip.decompress(path.read_bytes()))
            doc["study"]["visits"][0]["motors"] = [1, 2, 3, 4]
            path.write_bytes(gzip.compress(study._json(doc)))
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.validate(folder)


class TeacherWorld(unittest.TestCase):
    def test_four_limits(self):
        import torch

        p = torch.tensor([[0.0, 0, 0], [0.4, 0, 0], [0, 0, 0.21], [0, 0, 0], [0, 0, 0]])
        v = torch.zeros_like(p)
        v[0, 0], v[3, 1] = 0.5, 0.51
        q = torch.tensor([[1.0, 0, 0, 0]]).repeat(5, 1)
        q[-1] = torch.tensor([0.0, 1, 0, 0])
        rest = torch.zeros(5, 1)
        _, bits = study._flags((p, v, q, None, rest, torch.zeros_like(p), None))
        self.assertEqual(bits.tolist(), [15, 14, 13, 11, 7])

    def test_real_handoff_and_replay(self):
        import torch

        from lab.continual.loop import teacher

        # Stop just after the handoff so all branches act. Keep full search horizons.
        with (
            patch.multiple(study, BATCH=2, SEED=5013502, PACKETS=17),
            patch.object(teacher, "target", wraps=teacher.target) as target,
        ):
            rng = torch.random.get_rng_state()
            data = study._check(study._collect())
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            calls = [(call.args[2], call.kwargs["horizon"], len(call.args[0].u)) for call in target.call_args_list]
            self.assertEqual(
                calls, [(t, h, 2 if h == 8 else 6 if t < 16 else 8) for t in range(0, 17, 4) for h in (8, 16)]
            )
            for visit in data["visits"]:
                arms = visit["trials"]
                self.assertEqual(arms["online16"]["commands"][:16], arms["online"]["commands"][:16])
                self.assertEqual(len(arms["h16"]["commands"]), 5)
            self.assertEqual(data, study._collect())


if __name__ == "__main__":
    unittest.main()
