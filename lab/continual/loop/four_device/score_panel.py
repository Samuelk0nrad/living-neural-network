"""Score the four students in one completed local_study run, offline on one CPU thread."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("fresh_out_dir", type=Path)
    parser.add_argument("--tiny", action="store_true", help="four starts, 5 s flights, 8 transfer steps, 4 history")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--flight", action="store_true", help="only write flight.npz and flight.json")
    group.add_argument("--transfer", action="store_true", help="only write transfer.json")
    args = parser.parse_args(argv)
    train, out = args.train_dir, args.fresh_out_dir
    manifest = json.loads((train / "manifest.json").read_text())
    if {**manifest, "files": {}} != json.loads((train / "plan.json").read_text()):
        parser.error("Training plan does not match the final manifest")
    names = [lesson["name"] for lesson in manifest["study"]["lessons"]]
    if len(names) != 4 or len(set(names)) != 4 or any(not re.fullmatch(r"[a-z0-9_-]+", n) for n in names):
        parser.error("Expected four distinct student names")
    models = {n: train / f"control-{n}.npz" for n in names}
    if out.exists() or out.is_symlink():
        parser.error("Choose a fresh output directory")

    # Set these before importing the numerical libraries, including on GPU hosts.
    sys.dont_write_bytecode = True
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import torch

    from lab.continual.loop import cold_scan, local_compare, local_study

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    hashes = [manifest["files"][p.name] for p in models.values()]
    if hashes != [local_study.digest(p) for p in models.values()]:
        raise ValueError("Student weights differ from the final manifest")
    out.mkdir(parents=True)
    # Loading a trained model also seeds PyTorch. Keep this local to the panel.
    # Each evaluator seeds its own physical draws and uses the same worlds for all students.
    with torch.random.fork_rng(devices=[]):
        if not args.flight:
            start = time.process_time()
            report = local_compare.measure(
                train,
                seed=2320000,
                batch=4 if args.tiny else 32,
                steps=8 if args.tiny else 64,
                history=4 if args.tiny else 16,
                device="cpu",
                raw=True,
            )
            local_study.write(out / "transfer.json", report)
            print(f"transfer {time.process_time() - start:.2f} CPU s", flush=True)
        if not args.transfer:
            start = time.process_time()
            panel = cold_scan.score(
                models,
                seed=2534500,
                batch=4 if args.tiny else 96,
                seconds=5 if args.tiny else 20,
                channels=(12, 38),
                tied=False,
                device="cpu",
                pack=4 if args.tiny else 1,
            )
            summary = list(cold_scan.summary(panel))
            if json.loads(str(panel["panel"]))["weights"] != hashes:
                raise ValueError("Flight panel used different weights")
            with (out / "flight.npz").open("xb") as stream:
                np.savez_compressed(stream, **panel)
            local_study.write(out / "flight.json", summary)
            print(f"flight {time.process_time() - start:.2f} CPU s", flush=True)


if __name__ == "__main__":
    main()
