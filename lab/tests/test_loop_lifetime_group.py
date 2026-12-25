"""Compare independent lifetime fits on tiny, synthetic CPU streams."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import lifetime


@skipUnless(find_spec("torch"), "Training environment required")
class LifetimeGroup(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(lifetime, "PARTS", 3))
        self.enterContext(patch.object(lifetime, "STEPS", 4))
        torch.random.default_generator.manual_seed(78590)
        self.cfg = replace(
            lifetime.schedule("s64", 1240),
            seed=1_940_199,
            stream=1_849_113,
            steps=lifetime.STEPS,
            width=8,
            batch=16,
            updates=2,
            bound=0.07,
            layouts="4x2,5x1",
        )
        self.other = replace(self.cfg, seed=self.cfg.seed + 11, stream=self.cfg.stream + 5)
        self.models = [Loop(c.width, attention=bool(c.attention), change=c.change) for c in (self.cfg, self.other)]

    def compare(self, jobs):
        import torch

        from lab.continual.loop import lifetime_training as training
        from lab.continual.loop.lifetime_group import GroupBatch

        before = torch.get_rng_state()
        serial = [
            training.StreamBatch(deepcopy(model), cfg, "cpu", False, lifetime.setting(case))
            for model, (cfg, case) in zip(self.models, jobs, strict=True)
        ]
        grouped = GroupBatch(self.models, jobs, graph=False)
        self.assertEqual(len(list(grouped.net.parameters())), sum(len(list(m.parameters())) for m in self.models))
        history = []
        for j in range(self.cfg.updates):
            expected = torch.stack([batch(j) for batch in serial])
            actual = grouped(j)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(grouped.index.item(), lifetime.PARTS)
            self.assertEqual(actual.shape, (2, 5))
            history.append((actual, expected))
            for lane, (model, reference) in enumerate(zip(self.models, serial, strict=True)):
                rows = slice(lane * self.cfg.batch, (lane + 1) * self.cfg.batch)
                self.assertTrue(torch.equal(grouped.tape.price[rows], reference.tape.price))
                for name, source in vars(reference.tape.base).items():
                    if torch.is_tensor(source):
                        packed = getattr(grouped.tape.base, name)
                        part = (
                            packed[:, rows]
                            if name in {"noise", "commands", "periods", "retention", "responses", "impulse"}
                            else packed[rows]
                        )
                        self.assertTrue(torch.equal(part, source), name)
                for name, source in reference.tape.frames.items():
                    packed = grouped.tape.frames[name]
                    part = packed[:, :, rows] if name in {"commands", "noise", "draws"} else packed[:, rows]
                    if name == "donor":
                        part = part - rows.start
                    self.assertTrue(torch.equal(part, source), name)
                for packed, original in zip(training.values(grouped.old), training.values(reference.old), strict=True):
                    self.assertFalse(packed.requires_grad)
                    torch.testing.assert_close(packed[rows], original, atol=0, rtol=0)
                with torch.no_grad():
                    for x, y in zip(model.parameters(), reference.net.parameters(), strict=True):
                        torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
                        x.add_(x.grad, alpha=-0.01)
                        y.add_(y.grad, alpha=-0.01)
            # A second call must leave the preceding update's returned statistics intact.
            for actual, expected in history:
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_draws_clamps_gradients_and_continuation_across_independent_seeds(self):
        self.compare([(self.cfg, "s64"), (self.other, "s4096")])

    def test_memory_exchange_never_uses_another_controller(self):
        self.compare([(self.cfg, "exchange"), (self.other, "exchange")])

    def test_independent_memory_resets_and_disabled_supervision(self):
        jobs = [
            (replace(cfg, sensors=5, motors=1, auxiliary=0), case)
            for cfg, case in ((self.cfg, "hold"), (self.other, "clear"))
        ]
        self.compare(jobs)

    def test_reject_incompatible_inputs_before_training(self):
        from lab.continual.loop.lifetime_group import GroupBatch

        first, second = (self.cfg, "s64"), (self.other, "s64")
        for models, jobs in (
            (self.models, [first]),
            (self.models[:1] * 2, [first, second]),
            (self.models, [first, (self.other, "exchange")]),
            (self.models, [first, (replace(self.other, sensors=5, motors=1), "s64")]),
            (self.models, [first, (replace(self.other, bound=0.5), "s64")]),
        ):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                GroupBatch(models, jobs, graph=False)
        with self.assertRaises(ValueError):
            GroupBatch(self.models, [first, second], graph=True)
