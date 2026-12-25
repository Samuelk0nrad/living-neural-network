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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=lifetime.ALL_TRAIN, default=("varied","exchange"))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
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
