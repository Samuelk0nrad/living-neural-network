"""Check regenerated training fingerprints without reading any actual confirmation records."""

from unittest import TestCase
from unittest.mock import patch

from lab.continual.attention import transfer_confirm as confirm
from lab.continual.attention import volume


class ConfirmationDataTests(TestCase):
    def test_examples_are_specific_to_the_training_intervention_and_seed(self):
        def generated(init, *args):
            return None, {1: f"prefix-{init}", 8: f"base-{init}"}

        def variant(init, key):
            return None, {8: f"{key}-{init}", "original": f"base-{init}"}

        def expanded(init):
            return None, {8: f"base-{init}", 64: f"expand-{init}"}

        with (
            patch.object(confirm.scale, "prepare", generated),
            patch.object(confirm.physics_study, "prepare", variant),
            patch.object(confirm.density_data, "prepare", variant),
            patch.object(confirm.learning, "prepare", variant),
            patch.object(volume, "prepare", expanded),
        ):
            for study, case, source in (
                ("scale", "small-signed/adaptive", "base"),
                ("scale", "replay-signed/fixed8", "prefix"),
                ("physics", "direction-attention", "direction"),
                ("volume", "expand-small-original", "expand"),
                ("volume", "repeat-large-attention", "base"),
                ("density", "expanded-mean-signed", "expanded"),
                ("width", "root-largest-signed", "base"),
                ("twins", "source-contrast-large-attention", "source"),
            ):
                with self.subTest(study=study, case=case):
                    p = confirm.Protocol(study, case)
                    rows = [
                        {"role": role, "init": i, "data": f"{source if role == 'candidate' else 'base'}-{i}"}
                        for role in p.gpu
                        for i in p.INITS
                    ]
                    confirm.verify_examples(p, rows)
                    for role in p.gpu:
                        item = next(row for row in rows if row["role"] == role)
                        original = item["data"]
                        item["data"] = "different"
                        with self.assertRaisesRegex(ValueError, role):
                            confirm.verify_examples(p, rows)
                        item["data"] = original
