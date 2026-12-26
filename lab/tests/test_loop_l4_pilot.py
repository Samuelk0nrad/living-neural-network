"""Public precision screens and L4 timing arithmetic without training weights."""

from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import l4_pilot as pilot


class L4Pilot(TestCase):
    def test_exact_inventory_and_published_report(self):
        record = pilot.read()
        with patch.object(pilot.screen_archive, "load", wraps=pilot.screen_archive.load) as load:
            self.assertEqual(pilot.report(record), (pilot.ROOT / "l4-pilot.md").read_text())
        self.assertEqual([call.args[0].name for call in load.call_args_list], [f"precision-{k}.json.gz" for k in "abc"])
        rows = record["panels"].values()
        self.assertEqual(sum(len(row["lessons"]) for row in rows), 24)
        self.assertEqual(sum(row["replay_numeric_fields"] for row in rows), 43758)

    def test_rejects_relabelled_models_even_if_both_digests_match(self):
        record = pilot.read()
        lessons = record["panels"]["a"]["lessons"]
        lessons["relative"] = lessons["finer"]
        with self.assertRaisesRegex(ValueError, "Different model"):
            pilot.check(record)

    def test_rejects_incorrect_replay_and_inconsistent_deltas(self):
        for key in ("replay_reward", "l4_cpu_reward"):
            with self.subTest(key=key):
                record = pilot.read()
                record["panels"]["b"]["lessons"]["small"][key] += 0.001
                with self.assertRaisesRegex(ValueError, "replay"):
                    pilot.check(record)

    def test_two_workers_share_one_elapsed_interval(self):
        record = pilot.read()
        self.assertEqual(tuple(round(x, 2) for x in pilot.rates(record, "a")), (36.33, 21.97))
        self.assertEqual(tuple(round(x, 2) for x in pilot.rates(record, "bc")), (33.55, 25.65))
        record["wall_s"]["bc"] = 65
        with self.assertRaisesRegex(ValueError, "elapsed"):
            pilot.check(record)
