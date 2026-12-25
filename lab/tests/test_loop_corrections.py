"""Teaching local improvements must not put a private outcome on the real path."""

from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import effects, joint
from lab.continual.loop.config import CORRECTIONS


class CorrectionsStudy(TestCase):
    def test_return_only_control_must_share_the_precise_parent_and_training_stream(self):
        source = {"sha256": "parent", "step": 3072, "seed": 1200}
        recipe = asdict(effects.schedule("motor_only"))
        record = {"recipe": recipe, "step": 3072, "source": source}
        args = Path("test"), ("w3072", "cm3072"), (300, 301), ("online", "motor_only")
        net = SimpleNamespace(count=101640)
        with (
            patch.object(effects.archive, "digest", return_value="parent"),
            patch.object(effects.exercises, "model") as model,
        ):
            model.return_value = (net, record)
            effects.pilots(*args)
            for corrupted in ({"source": {**source, "sha256": "wrong"}}, {"recipe": {**recipe, "stream": 9876}}):
                model.return_value = (net, {**record, **corrupted})
                with self.assertRaisesRegex(ValueError, "schedule or predecessor"):
                    effects.pilots(*args)

    def test_nomination_restricts_the_forecast_choice_to_competitive_controllers(self):
        def result(reward, gain):
            return {
                "control": reward,
                "tests": {
                    d: {"160": {"choice": {"gain": -gain}, "common": {"choice": {"gain": gain}}}} for d in ("0", "40")
                },
            }

        rows = {k: result(-5, 1) for k in joint.SCREEN_MODELS}
        rows.update(cm3072=result(1, 0), w3072=result(8, 9), bx3072=result(2, 0), by3072=result(1, 0.2))
        chosen = joint.nominations(rows)
        self.assertEqual(chosen, {"driver": "bx3072", "reader": "by3072", "adequate": ["bx3072", "by3072"]})
        rows["cm3072"] = result(3, 0)
        self.assertEqual(joint.nominations(rows)["adequate"], [])
        rows.pop("cm3072")
        with self.assertRaises(ValueError):
            joint.nominations(rows)

    def test_examples_are_paired_and_registered(self):
        self.assertEqual(len(CORRECTIONS), 12)
        self.assertEqual(joint.CORRECTION["df"], "broad_real")
        self.assertEqual(joint.CORRECTION["dk"], "near_self")
        self.assertEqual(joint.CORRECTION["dp"], "rescaled_crossed")
        self.assertFalse(set(joint.CORRECTION_COMMON).intersection(joint.CORRECTION_OWN))
        expected = effects.schedule("amplify")
        for key in CORRECTIONS:
            cfg = effects.schedule(key)
            self.assertEqual(cfg, replace(expected, clock=key))
            self.assertEqual(cfg.shapes(), expected.shapes())
        with self.assertRaises(ValueError):
            replace(effects.schedule("near_crossed"), batch=1).shapes()


@skipUnless(find_spec("torch"), "Training environment required")
class CorrectionGradient(TestCase):
    def test_opposite_perturbations_clip_but_do_not_affect_uniform_references(self):
        import torch

        from lab.continual.loop import effect_learning as el

        u = torch.tensor([[[0.94, -0.98]], [[0.08, -0.5]], [[-0.7, 0.2]], [[0.3, 0.7]], [[0.1, -0.4]], [[0.5, 0.2]]])
        self.assertIs(el.challengers(u, "broad"), u)
        v = el.challengers(u, "near")
        torch.testing.assert_close(v[1], torch.tensor([[1.0, -1.0]]))
        torch.testing.assert_close(v[2], torch.tensor([[0.84, -0.88]]))
        torch.testing.assert_close(v[0], u[0], rtol=0, atol=0)
        torch.testing.assert_close(v[3:], u[3:], rtol=0, atol=0)
        torch.testing.assert_close(v, el.challengers(u, "rescaled"), rtol=0, atol=0)
        scores = torch.tensor([0.0, 1.0, 1.0, -1.0, 0.0, 1.0])[:, None, None, None].expand(-1, 4, 1, 1)
        prob = el.targets(scores, torch.zeros(1, 1), 4, True, reference_only=True)[1]
        self.assertEqual(prob.item(), 0.5)
        self.assertAlmostEqual(el.targets(scores, torch.zeros(1, 1), 4, True)[1].item(), 0.3)
        scores[1:3].fill_(-1)
        self.assertEqual(el.targets(scores, torch.zeros(1, 1), 4, True, reference_only=True)[1].item(), 0.5)

    def test_exact_positive_advantage_gradient_and_crossed_control(self):
        import torch

        from lab.continual.loop.effect_learning import correction_loss

        q = torch.tensor([[[0.0], [1.0]], [[0.1], [1.0]], [[-0.1], [0.9]]], dtype=torch.float64, requires_grad=True)
        real = torch.tensor(
            [[[0.0], [1.0]], [[0.25], [0.8]], [[-1.0], [1.03]]], dtype=torch.float64, requires_grad=True
        )
        predicted = (1 - real.detach()).requires_grad_()
        sent = q[0].detach().clone().requires_grad_()
        gradients = {}
        for teacher, values in (("real", real), ("self", predicted), ("crossed", predicted)):
            cost = correction_loss(sent, q, real, predicted, "near", teacher)
            self.assertEqual(float(cost.detach()), 0)
            grad, *blocked = torch.autograd.grad(cost, (sent, q, real, predicted), allow_unused=True)
            self.assertEqual(blocked, [None, None, None])
            gradients[teacher] = grad
            if teacher != "crossed":
                weight = (values[1:] - values[:1]).detach().clamp_min(0)
                regression = 64 * (weight * (sent - q[1:].detach()).square()).mean() / (0.1**2)
                torch.testing.assert_close(grad, torch.autograd.grad(regression, sent)[0])
        torch.testing.assert_close(gradients["self"].roll(1, 0), gradients["crossed"])
        self.assertFalse(torch.equal(gradients["real"], gradients["self"]))
        self.assertEqual(gradients["self"][1].item(), 0.0)
        self.assertLess(float(gradients["real"][0]), 0.0)
        self.assertGreater(float(gradients["self"][0]), 0.0)

    def test_same_commands_outputs_and_draws_before_an_update(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.online import live
        from lab.continual.loop.practice import Practice

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(833)
            net = Loop(8, attention=True, change=40)
            reference = None
            for key in ("motor_only", *CORRECTIONS):
                torch.manual_seed(917)
                cfg = replace(effects.schedule(key), batch=4, steps=8)
                env = Practice(cfg.batch, cfg.steps, 4, 2, "cpu", variety=4, fast=1)
                loss, stats = live(net, env, cfg)
                samples = stats[:3], torch.get_rng_state()
                if reference is None:
                    reference = samples
                for a, b in zip(reference, samples, strict=True):
                    self.assertTrue(torch.equal(a, b))
                for g in torch.autograd.grad(loss, tuple(net.parameters())):
                    self.assertTrue(torch.isfinite(g).all())
