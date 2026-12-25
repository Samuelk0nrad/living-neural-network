"""Optional full-size GPU check on independent training tapes. Writes only to temporary storage."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import lifetime, lifetime_training, train
from .cell import Loop


def compare(cfg, path, case):
    net = Loop(cfg.width, attention=bool(cfg.attention), change=cfg.change).to("cuda")
    with np.load(path, allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
    spec = lifetime.setting(case)
    batches = [
        tuple(
            lifetime_training.StreamBatch(net, replace(cfg, sensors=s, motors=m), "cuda", graph, spec)
            for graph in (True, False)
        )
        for s, m in ((8, 2), (5, 1))
    ]
    address = [p.grad.data_ptr() for p in net.parameters()]
    for j in (0, 1, 0):
        captured, eager = batches[j]
        stats = captured(j).clone()
        grads = [p.grad.clone() for p in net.parameters()]
        after = [v.clone() for v in lifetime_training.values(captured.old)]
        if not torch.equal(stats, eager(j)):
            raise ValueError("CUDA replay changed training statistics")
        for a, b in zip(after, lifetime_training.values(eager.old), strict=True):
            if not torch.isfinite(a).all() or not torch.equal(a, b):
                raise ValueError("CUDA replay changed a carried value")
        for a, p, ptr in zip(grads, net.parameters(), address, strict=True):
            if p.grad.data_ptr() != ptr or not torch.isfinite(a).all() or not torch.equal(a, p.grad):
                raise ValueError("CUDA replay changed a gradient or its storage")
        print("Matched eager", case, j, flush=True)


def resume(cfg, path, case):
    kw = {"initial": path, "lifetime": lifetime.setting(case), "record_clipping": True, "resume": True, "report": 1}
    with TemporaryDirectory() as d:
        a, b = Path(d) / "normal", Path(d) / "resumed"
        _, history = train.fit(cfg, a, **kw)
        train.fit(cfg, b, stop=1, **kw)
        _, after = train.fit(cfg, b, **kw)
        if history != after or (a / "step-3.npz").read_bytes() != (b / "step-3.npz").read_bytes():
            raise ValueError("CUDA resume changed the portable checkpoint")
        print("All statistics and final file match the uninterrupted run", flush=True)


def parallel(case, fits, *, existing=False):
    """Reproduce serial training, including every layout and one uneven interruption."""
    from .lifetime_parallel import Member, together

    report, end = (lifetime.REPORT, lifetime.REPORT) if existing else (2, 4)
    with TemporaryDirectory() as d:
        root = Path(d)
        members, expected = [], []
        for i in fits:
            lifetime.model("expanded", i)
            cfg, path = lifetime.schedule(case, i), lifetime.initial(i)
            members.append(Member(case, i, root / f"group-{i}", cfg, path))
            if existing:
                # Read only the original reference. Never restore its optimizer or
                # write to the real training folders during this verification.
                folder = lifetime.folder(case, i)
                if not (folder / f"step-{end}.npz").is_file():
                    raise FileNotFoundError("Run the single-fit reference first or omit --existing")
            else:
                folder = root / f"reference-{i}"
                train.fit(
                    cfg,
                    folder,
                    report=report,
                    stop=end,
                    initial=path,
                    resume=True,
                    lifetime=lifetime.setting(case),
                    record_clipping=True,
                )
                torch.cuda.empty_cache()
            expected.append(folder)
        if not existing:
            # Only the first member made it to the checkpoint. The other
            # members must finish these steps before the group can resume.
            m = members[0]
            train.fit(
                m.recipe,
                m.folder,
                report=report,
                stop=report,
                initial=m.initial,
                resume=True,
                lifetime=lifetime.setting(case),
                record_clipping=True,
            )
            torch.cuda.empty_cache()
        together(members, report=report, stop=end)
        for member, ref in zip(members, expected, strict=True):
            for step in range(report, end + 1, report):
                name = f"step-{step}.npz"
                if (ref / name).read_bytes() != (member.folder / name).read_bytes():
                    raise ValueError(f"Grouped run changed {case} {member.i} at {step}")
            if not existing:
                saved = torch.load(ref / "progress.pt", map_location="cpu", weights_only=True)["optimizer"]
                actual = member.optimizer.state_dict()
                if saved["param_groups"] != actual["param_groups"] or saved["state"].keys() != actual["state"].keys():
                    raise ValueError("Changed optimizer group or state inventory")
                for key, slots in saved["state"].items():
                    for field, value in slots.items():
                        if not torch.equal(value, actual["state"][key][field].cpu()):
                            raise ValueError(f"Changed optimizer {key} {field}")
            print("Matched serial", case, member.i, "through step", end, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=lifetime.ALL_TRAIN, default=("varied", "exchange"))
    parser.add_argument("--group", nargs="+", type=int, choices=lifetime.FITS)
    parser.add_argument("--existing", action="store_true", help="Compare with the first saved serial checkpoint")
    args = parser.parse_args()
    if args.existing and not args.group:
        parser.error("--existing requires --group")
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.group:
        if len(set(args.group)) != len(args.group) or len(args.group) < 2:
            parser.error("Use two or more distinct training fits")
        torch.set_num_threads(1)
        for case in args.cases:
            parallel(case, args.group, existing=args.existing)
            torch.cuda.empty_cache()
        return
    cfg = replace(lifetime.schedule("varied", 1240), updates=3, stream=97129031, layouts="8x2,5x1")
    path = lifetime.initial(1240)
    lifetime.model("expanded", 1240)
    for case in args.cases:
        compare(cfg, path, case)
        torch.cuda.empty_cache()
        resume(cfg, path, case)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
