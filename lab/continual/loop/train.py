"""Train the same recurrent weights through simulated experience. CUDA graphs are optional."""

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .cell import Loop
from .config import FUTURES, ONLINE, STAMP, TIME_FEATURE, Recipe
from .learning import teach
from .mechanics import Mechanism
from .online import live
from .practice import Practice


class BatchStep:
    """Capture only the Monte Carlo loss and gradients. Keep the optimizer eager."""

    def __init__(self, net, recipe, device, pretrain, graph, *, rehearsal=None):
        self.graph = None

        def backward():
            net.zero_grad(set_to_none=False)
            generate = Mechanism if recipe.variety in (8, 9) else Practice
            env = generate(
                recipe.batch,
                recipe.steps,
                recipe.sensors,
                recipe.motors,
                device,
                variety=recipe.variety,
                fast=recipe.fast,
            )
            if recipe.clock in FUTURES and not pretrain:
                from .future import practice

                loss, stats = practice(net, env, recipe)
            elif recipe.clock in ("paths", "detached") and not pretrain:
                from .branches import explore

                loss, stats = explore(net, env, recipe)
            elif recipe.clock in ONLINE and not pretrain:
                loss, stats = live(net, env, recipe)
            else:
                loss, stats = teach(net, env, recipe, pretrain=pretrain)
            loss.backward()
            if rehearsal is not None:
                # The same generated worlds supply both histories. Add the
                # physics gradient before the single clip and optimizer step.
                rehearsal(net, env, recipe)
            return stats

        self.run = backward
        if graph:
            # Leave random number generation inside the graph, including world
            # parameters. Each replay trains on entirely new simulated lives.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    backward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.stats = backward()

    def __call__(self):
        if self.graph is None:
            return self.run()
        self.graph.replay()
        return self.stats


def save(path, net, recipe, step, history, source=None, *, verify_existing=False):
    arrays = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    meta = {"recipe": asdict(recipe), "step": step, "history": history}
    if source is not None:
        meta["source"] = source
    with path.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, **arrays, meta=json.dumps(meta))
    if verify_existing and path.exists():
        if path.read_bytes() != path.with_suffix(".part").read_bytes():
            raise ValueError(f"Different existing training state at {path}")
        path.with_suffix(".part").unlink()
        return
    path.with_suffix(".part").replace(path)


def _snapshot(folder, path, optimizer, device, graph, report):
    """Keep transient continuation state outside the portable inference files."""
    tmp = folder / "progress.tmp"
    torch.save(
        {
            "file": path.name,
            "digest": hashlib.sha256(path.read_bytes()).hexdigest(),
            "optimizer": optimizer.state_dict(),
            "device": device,
            "graph": graph,
            "report": report,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
        },
        tmp,
    )
    tmp.replace(folder / "progress.pt")


def _random_state(progress):
    torch.set_rng_state(progress["cpu"])
    if progress["cuda"] is not None:
        torch.cuda.set_rng_state(progress["cuda"])


def _record_limits(folder, step, metrics, multipliers):
    """Keep the per-update norms for the sample-count study outside the controller."""
    data = torch.stack((metrics[:, -1], multipliers), dim=1).cpu().numpy()
    path = folder / f"norms-{step}.npy"
    if path.exists():
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), data)
        return
    with path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, data, allow_pickle=False)
    path.with_suffix(".tmp").replace(path)


def _check_limits(folder, history, enabled, limit):
    """A continuation cannot recover missing measurements for earlier steps."""
    previous = 0
    for row in history:
        step = int(row[0])
        path = folder / f"norms-{step}.npy"
        if enabled != path.is_file():
            raise ValueError(f"Gradient recording changed or missing at step {step}")
        if enabled:
            data = np.load(path, allow_pickle=False)
            if (
                data.dtype != np.float32
                or data.shape != (step - previous, 2)
                or not np.isfinite(data).all()
                or (data < 0).any()
            ):
                raise ValueError(f"Invalid gradient record at step {step}")
            norm, mult = data.T
            np.testing.assert_allclose(mult, np.minimum(limit / (norm + 1e-6), 1), rtol=2e-6, atol=1e-8)
            values = np.stack((norm, mult < 1, mult), axis=1).mean(0, dtype=np.float64)
            np.testing.assert_allclose(values, row[6:9], rtol=2e-6, atol=1e-8)
        previous = step


def _optimizer_groups(net, recipe, source, step):
    """Reconstruct the last update of each group, including groups still frozen."""
    # Each phase starts a fresh AdamW. The boundary file still belongs to pretraining.
    if step <= recipe.pretrain:
        count = recipe.pretrain
    else:
        step -= recipe.pretrain
        count = recipe.updates
    rate = _rate(recipe.lr, step - 1, count)
    coverage = source.get("coverage", {})
    if coverage.get("restart"):
        from .coverage import restart_multipliers

        rate *= restart_multipliers(coverage["case"], count)[step - 1]
    if "lesson" not in source:
        return [(list(net.parameters()), step, rate)]

    from .warm_learning import Updates, release_scale

    staged = Updates(net, recipe, source["lesson"])
    # No gradients or moments accrue while the release scale is zero.
    updates = sum(release_scale(staged.release, j, staged.prefix) > 0 for j in range(step))
    scale = release_scale(staged.release, step - 1, staged.prefix)
    return [(staged.motor, step, rate), (staged.protected, updates, rate * scale)]


def _check_optimizer(saved, net, step, device, *, recipe=None, source=None):
    """Validate AdamW before loading it or accepting an already completed run."""
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise TypeError("Unexpected optimizer or parameter inventory")
    groups, state = saved.get("param_groups"), saved["state"]
    if (
        not isinstance(groups, list)
        or not groups
        or any(not isinstance(group, dict) or group.get("fused") is not (device == "cuda") for group in groups)
    ):
        raise ValueError("Unexpected optimizer groups")
    if recipe is None:
        expected = [(list(net.parameters()), step, groups[0].get("lr"))]
    else:
        expected = _optimizer_groups(net, recipe, source or {}, step)
    reference = torch.optim.AdamW(
        [{"params": params, "lr": rate} for params, _, rate in expected], fused=device == "cuda"
    )
    if groups != reference.state_dict()["param_groups"]:
        raise ValueError("Unexpected optimizer settings, learning rate or parameter inventory")
    slots = [(p, updates) for params, updates, _ in expected for p in params]
    if set(state) != {i for i, (_, updates) in enumerate(slots) if updates}:
        raise ValueError("Unexpected optimizer state inventory")
    for i, record in state.items():
        p, updates = slots[i]
        if (
            not isinstance(record, dict)
            or set(record) != {"step", "exp_avg", "exp_avg_sq"}
            or not torch.is_tensor(record["step"])
            or record["step"].ndim != 0
            or record["step"].dtype not in (torch.float32, torch.float64)
            or float(record["step"]) != updates
            or any(
                not torch.is_tensor(m) or m.shape != p.shape or m.dtype != p.dtype or not torch.isfinite(m).all()
                for m in (record["exp_avg"], record["exp_avg_sq"])
            )
            or (record["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("Optimizer step or moments do not match the checkpoint")


def _resume(folder, net, recipe, source, device, graph, report):
    progress = None
    if (folder / "progress.pt").exists():
        progress = torch.load(folder / "progress.pt", map_location="cpu", weights_only=True)
        path = folder / progress["file"]
        if (
            (device, graph, report) != (progress["device"], progress["graph"], progress["report"])
            or path.parent != folder
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != progress["digest"]
        ):
            raise ValueError("Mismatched continuation point or execution settings")
    elif recipe.pretrain and recipe.stream and (folder / f"step-{recipe.pretrain}.npz").exists():
        # A fresh optimizer and a separately seeded stream begin at this exact
        # boundary. No optimizer state is needed from prediction pretraining.
        path = folder / f"step-{recipe.pretrain}.npz"
    else:
        return 0, [], None
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        step = meta["step"]
        if (
            meta["recipe"] != asdict(recipe)
            or meta.get("source") != source
            or path.name != f"step-{step}.npz"
            or not 1 <= step <= recipe.pretrain + recipe.updates
            or meta["history"][-1][0] != step
        ):
            raise ValueError("Incompatible training history")
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
    if progress is not None:
        _check_optimizer(progress.get("optimizer"), net, step, device, recipe=recipe, source=source)
    print("Continuing", path, flush=True)
    return step, [tuple(r) for r in meta["history"]], progress


def _initialize(recipe, initial, device):
    """Load the same starting weights for a single run or a member of a concurrent group."""
    torch.manual_seed(recipe.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    net = Loop(
        recipe.width, attention=recipe.attention, change=recipe.change, time_feature=recipe.clock in TIME_FEATURE
    ).to(device)
    if recipe.clock in STAMP:
        with torch.no_grad():
            net.mix.weight[:, -1].zero_()
    source = None
    if initial is not None:
        with np.load(initial, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            inherited = Recipe(**meta["recipe"])
            split = inherited.attention == 1 and recipe.attention == 2
            if (inherited.width, inherited.change) != (recipe.width, recipe.change) or (
                inherited.attention != recipe.attention and not split
            ):
                raise ValueError("Initial checkpoint uses a different architecture")
            state = {k: torch.from_numpy(data[k]) for k in net.state_dict()}
            if split:
                weight = state["read.weight"]
                state["read.weight"] = torch.cat((weight, weight[7:8]))
            if net.time_feature and inherited.clock not in TIME_FEATURE:
                extra = net.mix.weight.detach().cpu()[:, -1:]
                state["mix.weight"] = torch.cat((state["mix.weight"], extra), dim=1)
            net.load_state_dict(state)
            source = {
                "sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
                "seed": inherited.seed,
                "step": meta["step"],
            }
    return net, source


def _summarize(stats, record_clipping, norm_limit):
    batch_metrics = torch.stack(stats)
    metrics = batch_metrics.mean(0).tolist()
    scale = None
    if record_clipping:
        # Measure after the updates. Reconstruct the factor used
        # by clip_grad_norm_ from each pre-clip norm, not its mean.
        scale = (norm_limit / (batch_metrics[:, -1] + 1e-6)).clamp(max=1.0)
        metrics.extend(((scale < 1).float().mean().item(), scale.mean().item()))
    return batch_metrics, metrics, scale


def release_graphs():
    """Release captures retained through reference cycles before the next independent GPU fit."""
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def _rate(start, j, count):
    return start * (0.55 + 0.45 * math.cos(math.pi * (j / count)))


def _step(net, optimizer, rate, norm_limit):
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), norm_limit)
    optimizer.param_groups[0]["lr"] = rate
    optimizer.step()
    return norm


def fit(
    recipe,
    folder,
    *,
    device="cuda",
    graph=True,
    report=128,
    initial=None,
    stop=None,
    resume=False,
    lesson=None,
    record_clipping=False,
    lifetime=None,
    coverage=None,
    norm_limit=0.5,
    record_limits=False,
):
    start = time.perf_counter()
    sizes = recipe.batches()
    if (
        not math.isfinite(norm_limit)
        or norm_limit <= 0
        or (norm_limit != 0.5 or record_limits)
        and (coverage is None or not record_clipping)
    ):
        raise ValueError("Alternative global limits require physical practice with gradient measurements")
    if stop is not None and not 1 <= stop <= recipe.pretrain + recipe.updates:
        raise ValueError("The chosen update is outside this training schedule")
    folder.mkdir(parents=True, exist_ok=True)
    net, source = _initialize(recipe, initial, device)
    if lesson is not None:
        if source is None or recipe.pretrain:
            raise ValueError("Motor warm-up needs a separate pretrained checkpoint")
        source["lesson"] = lesson
    if lifetime is not None:
        if source is None or recipe.pretrain or lesson is not None or not record_clipping:
            raise ValueError("Lifetime practice needs a shared parent and ordinary online optimizer")
        source["lifetime"] = lifetime
    frozen_parent = None
    rate_scale = None
    window_settings = coverage
    if coverage is not None:
        if (
            source is None
            or recipe.pretrain
            or lesson is not None
            or lifetime is not None
            or not record_clipping
            or device not in ("cpu", "cuda")
            or (device == "cpu" and graph)
            or recipe.clock != "online"
            or report < 8
            or report % 8
            or recipe.updates % 8
            or (stop is not None and stop % report)
        ):
            raise ValueError("Coverage practice needs complete groups and an online continuation")
        source["coverage"] = coverage
        source["threads"] = torch.get_num_threads()
        if norm_limit != 0.5:
            source["norm_limit"] = norm_limit
        if device == "cuda":
            from .coverage import EXECUTION

            source["execution"] = {**EXECUTION, "graph": graph}
        if coverage.get("restart"):
            from .coverage import restart_multipliers, setting

            if coverage != setting(coverage["case"]):
                raise ValueError("Unexpected learning rate ramp")
            rate_scale = restart_multipliers(coverage["case"], recipe.updates)
            window_settings = setting("lag")
        if coverage.get("preserve"):
            from .preserve import freeze

            # A resumed student must still compare to the unmodified parent.
            frozen_parent = freeze(net)
    print(asdict(recipe), "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    history = []
    iteration = 0
    progress_state = None
    if resume:
        iteration, history, progress_state = _resume(folder, net, recipe, source, device, graph, report)
        if history and record_clipping != (len(history[-1]) == 9):
            raise ValueError("Gradient reporting changed at continuation")
        if coverage is not None:
            _check_limits(folder, history, record_limits, norm_limit)
        if stop is not None and iteration > stop:
            raise ValueError("Continuation point is beyond the requested stop")
        if iteration == stop or iteration == recipe.pretrain + recipe.updates:
            return net, history
    for pretrain, count in ((True, recipe.pretrain), (False, recipe.updates)):
        done = iteration - (0 if pretrain else recipe.pretrain)
        if not count or done >= count:
            continue
        if not done and progress_state is not None:
            _random_state(progress_state)
        staged = None
        if lesson is None:
            optimizer = torch.optim.AdamW(net.parameters(), lr=recipe.lr, fused=device == "cuda")
        else:
            from .warm_learning import Updates

            staged = Updates(net, recipe, lesson)
            optimizer = staged.optimizer
        batches = {}
        paired = None
        if coverage is not None and device == "cuda":
            from .cuda_windows import CudaWindows

            paired = CudaWindows(net, recipe, window_settings, parent=frozen_parent, graph=graph)
        elif coverage is not None and coverage.get("pairing"):
            from .coverage import setting
            from .paired_batches import PairedBatches

            if coverage != setting(coverage["case"]):
                raise ValueError("Unexpected paired batch configuration")
            # One scheduler coordinates row halves and carried state across all layouts.
            paired = PairedBatches(net, recipe, coverage["case"])
        for size in dict.fromkeys(sizes):
            batch_recipe = replace(recipe, sensors=size[0], motors=size[1], variety=size[2])
            if paired is not None:
                batches[size] = paired
            elif coverage is not None:
                from .rigs import Windows

                batches[size] = Windows(net, batch_recipe, window_settings, parent=frozen_parent)
            elif lifetime is None:
                batches[size] = BatchStep(
                    net,
                    batch_recipe,
                    device,
                    pretrain,
                    graph and device == "cuda",
                    rehearsal=staged.rehearsal if staged is not None else None,
                )
            else:
                from .lifetime_training import StreamBatch

                batches[size] = StreamBatch(net, batch_recipe, device, graph and device == "cuda", lifetime)
        if recipe.stream:
            # Keep post-training experience independent of initialization,
            # graph warmup and the amount of pretraining.
            torch.manual_seed(recipe.stream + int(pretrain) * 10000000)
        if done:
            # Capture/warm-up consumes draws, so restore the saved stream last.
            optimizer.load_state_dict(progress_state["optimizer"])
            _random_state(progress_state)
        progress_state = None
        print("ready", round(time.perf_counter() - start, 2), "s", flush=True)
        stats = []
        for j in range(done, count):
            if not pretrain and recipe.reuse and j % recipe.reuse == 0:
                # The physical draws, disturbances, and exploration tape
                # repeat. Changed policy weights still change the trajectory.
                torch.manual_seed(recipe.stream)
            if staged is not None:
                staged.prepare(j)
            batch = batches[sizes[j % len(sizes)]]
            values = batch() if lifetime is None and coverage is None else batch(j)
            rate = _rate(recipe.lr, j, count)
            if rate_scale is not None:
                rate *= rate_scale[j]
            if staged is None:
                norm = _step(net, optimizer, rate, norm_limit)
            else:
                norm = staged.step(j, rate)
            stats.append(torch.cat((values, norm[None])))
            iteration += 1
            if (j + 1) % report == 0 or j + 1 == count or iteration == stop:
                batch_metrics, metrics, scale = _summarize(stats, record_clipping, norm_limit)
                if not np.all(np.isfinite(metrics)):
                    raise FloatingPointError((iteration, metrics))
                print(
                    "pre" if pretrain else "drive",
                    iteration,
                    *(round(x, 6) for x in metrics),
                    round(time.perf_counter() - start, 2),
                    "s",
                    flush=True,
                )
                history.append((iteration, *metrics))
                if record_limits:
                    _record_limits(folder, iteration, batch_metrics, scale)
                stats.clear()
                path = folder / f"step-{iteration}.npz"
                save(path, net, recipe, iteration, history, source, verify_existing=resume)
                if resume:
                    _snapshot(folder, path, optimizer, device, graph, report)
                if iteration == stop:
                    return net, history
        del batch, batches
    return net, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(Recipe()).items():
        parser.add_argument(
            "--" + key.replace("_", "-"), type=type(value) if key != "auxiliary" else float, default=value
        )
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--report", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Save and resume optimizer state at reporting intervals")
    args = parser.parse_args()
    fit(
        Recipe(**{k: vars(args)[k] for k in asdict(Recipe())}),
        args.folder,
        device=args.device,
        graph=not args.eager,
        report=args.report,
        initial=args.initial,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
