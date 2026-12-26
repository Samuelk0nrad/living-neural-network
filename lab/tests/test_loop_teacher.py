"""CPU checks for optional training labels on fresh, generated practice worlds."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

TORCH = find_spec("torch") is not None
if TORCH:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from lab.continual.loop import local_study, pulse
    from lab.continual.loop.actuator_lesson import apply_strength
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.teacher import target
else:
    TorchDispatchMode = object


class Static(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        aten = torch.ops.aten
        if func in (aten._local_scalar_dense.default, aten.nonzero.default, aten.lift_fresh.default):
            raise AssertionError(f"Host scalar, dynamic shape or tensor literal in {func}")
        return func(*args, **(kwargs or {}))


def held(env, state, u, t, horizon=16):
    rewards = []
    for k in range(t, t + horizon):
        state, reward = env.step(state, u, k)
        rewards.append(reward[:, 0])
    return sum(rewards) / horizon


def serial_search(env, state, t, u):
    """Independent reference. Replay each alternative separately, including zero."""
    candidate = u.detach().requires_grad_()
    (g,) = torch.autograd.grad(held(env, state, candidate, t).sum(), candidate)
    step = g / g.square().mean(1, True).sqrt().clamp_min(1e-10)
    best, high = u, held(env, state, u, t)
    for size in (0.003, 0.012, 0.04, 0.12, 0.28, 0.52, 0.98):
        trial = (u + size * step).clamp(-1, 1)
        value = held(env, state, trial, t)
        best = torch.where((value > high)[:, None], trial, best)
        high = torch.maximum(value, high)
    return best


@unittest.skipUnless(TORCH, "Training checks require torch")
class Teacher(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(5013100)

    def test_exact_cold_search_repeats_and_restarts_at_current_state(self):
        env = pulse.generate(pulse.Shape("cold", 38, 4), 16, 157, "cpu")
        world = env.start()
        for t in (0, 4):
            saved = tuple(x.clone() for x in world)
            rng = torch.get_rng_state()
            one = target(env, world, t)
            with torch.no_grad():
                again = target(env, world, t)
            self.assertTrue(torch.equal(one, again))
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            torch.testing.assert_close(world, saved, atol=0, rtol=0)
            expected = serial_search(env, world, t, env.u)
            torch.testing.assert_close(one, expected, atol=0, rtol=0)
            two = target(env, world, t, iterations=2)
            torch.testing.assert_close(two, serial_search(env, world, t, expected), atol=0, rtol=0)
            self.assertTrue(torch.equal(two, target(env, world, t, initial=one)))
            for k in range(t, t + 4):
                world, _ = env.step(world, one, k)

    def test_held_return_never_decreases_across_practice_families(self):
        for shape in dict.fromkeys(local_study.FAMILIES.values()):
            with self.subTest(shape=shape):
                env = pulse.generate(shape, 4, 20, "cpu")
                world = env.start()
                for t in range(4):
                    world, _ = env.step(world, env.commands[t], t)
                u = target(env, world, 4)
                self.assertEqual(u.shape, env.u.shape)
                self.assertFalse(u.requires_grad)
                self.assertTrue((u.abs() <= 1).all())
                self.assertTrue((held(env, world, u, 4) + 2e-6 >= held(env, world, env.u, 4)).all())

    def test_packed_fits_with_different_histories_match_separate_calls(self):
        for family in ("base", "arm", "flight", "cold"):
            with self.subTest(family=family):
                env = pulse.generate(local_study.FAMILIES[family], 4, 20, "cpu")
                packed = pulse.replicate(env, 3)
                world = packed.start()
                for t in range(4):
                    a = env.commands[t]
                    world, _ = packed.step(world, torch.cat((a, -a, env.u)), t)
                separate = [target(env, part, 4) for part in zip(*(v.chunk(3) for v in world), strict=True)]
                together = target(packed, world, 4)
                torch.testing.assert_close(together, torch.cat(separate), rtol=2e-5, atol=2e-6)
                self.assertFalse(torch.equal(separate[0], separate[1]))

    def test_permuting_ports_before_a_decision_permutes_only_the_label(self):
        env = pulse.generate(pulse.Shape("cold", 12, 4), 12, 20, "cpu")
        world = env.start()
        for t in range(4):
            world, _ = env.step(world, env.commands[t], t)
        # Rewire newly issued commands only. The previous queue stays intact.
        wired = apply_strength(env, "swap", at=4)
        wired._swap = torch.rand_like(env.u).argsort(1)
        label = target(env, world, 4)
        changed = target(wired, world, 4)
        torch.testing.assert_close(changed.gather(1, wired._swap), label, rtol=2e-5, atol=2e-6)
        self.assertFalse(torch.equal(label, changed))

    def test_control_labels_are_private_and_leave_the_native_gradient_intact(self):
        source = pulse.generate(local_study.LINKS, 4, 20, "cpu")
        frozen = Loop(5).requires_grad_(False)
        saved = {k: v.clone() for k, v in frozen.state_dict().items()}
        net = pulse.Packed([frozen, Loop(5)])
        spec = pulse.LessonBatch((pulse.Lesson("first"), pulse.Lesson("second")), 4, "cpu")
        params = tuple(net.parameters())
        baseline, stats = pulse.control(net, source, spec, steps=6)
        reference = torch.autograd.grad(baseline, params)
        step = type(source).step
        terms = {}

        def at_decision(env, world, u, t):
            if t % 4 == 0:

                def check(branch, state, command, k):
                    if k == t:
                        for x, y in zip(state, world, strict=True):
                            self.assertFalse(x.requires_grad)
                            self.assertNotEqual(x.data_ptr(), y.data_ptr())
                    return step(branch, state, command, k)

                with patch.object(type(env), "step", check):
                    label = target(env, world, t)
                self.assertIsNone(label.grad_fn)
                terms[t] = (u - label).square().mean()
            return step(env, world, u, t)

        with patch.object(type(source), "step", at_decision):
            loss, current = pulse.control(net, source, spec, steps=6)
        self.assertEqual(list(terms), [0, 4])
        self.assertTrue(all(p.grad is None for p in params))
        torch.testing.assert_close((loss, current), (baseline, stats), rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(loss, params, retain_graph=True), reference, rtol=0, atol=0)
        gradients = torch.autograd.grad(sum(terms.values()), params)
        self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
        torch.testing.assert_close(frozen.state_dict(), saved, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in frozen.parameters()))

    def test_only_step_return_is_needed_and_zero_is_an_actual_candidate(self):
        class Scores:
            def __init__(self):
                self.u = torch.ones(3, 1)

            def step(self, world, u, t):
                return world, -(world[0] - u).square()

        env = Scores()
        world = (torch.tensor([[0.0001], [-0.04], [0.98]], requires_grad=True),)
        expected = torch.tensor([[0.0], [-0.04], [0.98]])
        self.assertTrue(torch.equal(target(env, world, 0), expected))
        seed = torch.tensor([[0.4], [-0.3], [1.4]], requires_grad=True)
        env.step = lambda state, u, t: (state, torch.ones_like(u))
        tied = target(env, world, 0, initial=seed, iterations=2)
        self.assertFalse(tied.requires_grad)
        self.assertTrue(torch.equal(tied, seed.clamp(-1, 1)))
        self.assertIsNone(seed.grad)
        self.assertIsNone(world[0].grad)

    def test_static_operations_and_preallocated_scale_vector(self):
        env = pulse.generate(local_study.FLIGHT, 3, 8, "cpu")
        world = env.start()
        sizes = (0.01, 0.1, 0.9)
        vector = env.u.new_tensor(sizes)
        with Static():
            first = target(env, world, 0, horizon=3, scales=sizes)
            second = target(env, world, 0, horizon=3, scales=vector)
        self.assertTrue(torch.equal(first, second))

    def test_invalid_settings_and_mismatched_fits(self):
        env = pulse.generate(local_study.BASIC, 4, 20, "cpu")
        for options in (
            {"horizon": 0},
            {"iterations": True},
            {"scales": ()},
            {"scales": (-1,)},
            {"scales": env.u},
            {"initial": env.u[:2]},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                target(env, env.start(), 0, **options)
        with self.assertRaises(ValueError):
            target(env, pulse.replicate(env, 2).start(), 0)
