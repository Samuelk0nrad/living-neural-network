"""The matched-update run uses the early physics parent and the standard 500-packet clock."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, cohort, equal, post, pretraining, streaming


class Equal(TestCase):
    def test_exact_parents_and_same_recipes(self):
        for i in cohort.FITS:
            self.assertEqual(post.initial("equal", i), pretraining.files(i, 6144))
            self.assertEqual(post.initial("physics", i), pretraining.files(i, 8192))
            self.assertEqual(post.initial("direct", i), archive.location("base", i))
            self.assertEqual(post.schedule(i).updates, 3072)
            self.assertEqual(post.path("equal", i).parent, equal.ROOT / "models")
            self.assertNotIn("equal", post.CASES)

    def test_real_clock_reproduces_the_standard_comparison(self):
        # A tiny visit using the same controller for both code paths.
        from lab.tests.test_loop_allocation import net

        w = net(661)
        with (
            patch.object(equal, "model", return_value=w),
            patch.object(post, "seeds", return_value=list(range(cohort.LIVES))),
        ):
            actual = equal._run((1242, "cartpole", 40))
            baseline, _ = streaming.compare(w, "cartpole", list(range(cohort.LIVES)), 40, methods=("twice",))
            np.testing.assert_array_equal(actual, baseline[0])
            self.assertTrue((actual[:, 5] == 2).all())

    def test_scores_are_paired_by_fit_with_transfer_separate(self):
        shape = (len(cohort.FITS), len(archive.BODIES), 2, cohort.LIVES, len(streaming.FIELDS))
        data = {k: np.zeros(shape) for k in ("direct", "physics", "equal")}
        v = np.arange(len(cohort.FITS)) / 10
        data["equal"][:, :7, ..., 0] = v[:, None, None, None]
        data["physics"][:, 7:, ..., 0] = 0.71
        stats = equal.summarize(data)
        self.assertAlmostEqual(stats["records"]["physics"]["transfer"], 0.71)
        self.assertAlmostEqual(stats["tests"]["equal-direct"]["gain"], v.mean())
        self.assertAlmostEqual(stats["tests"]["physics-equal"]["gain"], -v.mean())

    def test_trial_rejects_bad_clock_and_identity(self):
        a = np.zeros((len(archive.BODIES), 2, cohort.LIVES, len(streaming.FIELDS)))
        a[..., 5] = 2
        with (
            TemporaryDirectory() as root,
            patch.object(equal, "ROOT", Path(root)),
            patch.object(equal, "identity", return_value={"fit": 1241}),
        ):
            f = equal.path(1241)
            f.parent.mkdir(parents=True)
            np.savez(f, values=a, fit=1240)
            with self.assertRaises(ValueError):
                equal.read(1241)
            np.savez(f, values=a, fit=1241)
            np.testing.assert_array_equal(equal.read(1241), a)
            a[..., 5] = 1
            np.savez(f, values=a, fit=1241)
            with self.assertRaises(ValueError):
                equal.read(1241)
