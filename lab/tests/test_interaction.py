import unittest

from research.tools.interaction import interaction


def result(*values, stamp=None):
    life = dict(metrics={"final": 1}, per_seed=[{"final": v} for v in values])
    return dict(brain="test", scale=1, seeds=list(range(len(values))), world_stamp=stamp,
                lives={"turn": life, "exam_extra": life})


class InteractionTests(unittest.TestCase):
    def test_saturated_gain_is_still_nonnegative_against_each_component(self):
        rows = interaction(result(0, 0), result(.5, .25), result(.75, 1), result(1, 1))
        self.assertEqual(list(rows), ["turn"])
        self.assertEqual(rows["turn"]["interaction"], -.25)
        self.assertEqual(rows["turn"]["vs_first"], [.5, .75])
        self.assertEqual(rows["turn"]["vs_second"], [.25, 0.])

    def test_subsetting_retains_paired_reversals(self):
        rows = interaction(result(0, 1, 2), result(1, 2, 1), result(1, 0, 2),
                           result(1, 1, 3), seeds=[2, 0])
        self.assertEqual(rows["turn"]["vs_first"], [2, 0])
        self.assertEqual(rows["turn"]["per_seed"], [2, -1])

    def test_mismatch_between_components_is_rejected_even_when_baseline_is_older(self):
        with self.assertRaisesRegex(ValueError, "source changed"):
            interaction(result(0), result(0, stamp="a"), result(0, stamp="b"), result(0))
        with self.assertRaisesRegex(ValueError, "Different seeds"):
            interaction(result(0), result(0), result(0, 1), result(0))
