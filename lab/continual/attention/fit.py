"""Train only the historical confidences. PyTorch is optional outside this script."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import demo, file_trials, scale_current, selection
from . import examples, trust

BATCH = 256
EPOCHS = 8
RATE = 0.003
OUTPUT = trust.CACHE / "trust"


def train(init, case, rows, *, device="cpu", passes=EPOCHS):
    import torch

    mode, length, _ = trust.LEARNED[case]
    raw = examples.window(rows, length)
    weights = {k: torch.tensor(a, device=device, requires_grad=True) for k, a in trust.initialize(init, case).items()}
    data = {k: torch.as_tensor(np.ascontiguousarray(a), device=device) for k, a in raw.items()}
    eye = torch.eye(length, dtype=torch.float64, device=device)
    optimizer = torch.optim.Adam(list(weights.values()), lr=RATE, foreach=True)
    order = np.random.default_rng([init, 7303])
    trace = []
    n = len(raw["valid"])
    if n % BATCH or not n or passes < 1:
        raise ValueError("Expected complete minibatches and positive passes")
    for _ in range(passes):
        schedule = torch.as_tensor(order.permutation(n), device=device).split(BATCH)
        values = []
        for index in schedule:
            batch = {key: torch.index_select(a, 0, index) for key, a in data.items()}
            optimizer.zero_grad(set_to_none=True)
            predicted = examples.predict(batch, weights, mode, eye, xp=torch)
            loss = examples.loss(predicted, batch["target"])
            loss.backward()
            optimizer.step()
            values.append(loss.detach())
        trace.append(torch.stack(values).mean().item())
        if not np.isfinite(trace[-1]):
            raise ValueError(f"{init} {case} produced a non-finite loss")
    check = {k: a[:BATCH] for k, a in data.items()}
    with torch.no_grad():
        final = examples.predict(check, weights, mode, eye, xp=torch).cpu().numpy()
    result = {k: a.detach().cpu().numpy() for k, a in weights.items()}
    recorded = {k: a[:BATCH] for k, a in raw.items()}
    predicted = examples.predict(recorded, result, mode, np.eye(length))
    np.testing.assert_allclose(predicted, final, atol=1e-8, rtol=0)
    return result, trace


def fit_cases(init, path, cases, folder, device):
    import torch

    torch.set_num_threads(1)
    model = demo.load(path, centered=True)
    folder.mkdir(parents=True, exist_ok=True)
    for varied in (True, False):
        group = [k for k in cases if trust.LEARNED[k][2] == varied]
        if not group:
            continue
        data = examples.dataset(model, init, varied)
        for case in group:
            start = perf_counter()
            rule, trace = train(init, case, data, device=device)
            prepared = trust.configure(model, case, rule)
            target = trust.checkpoint(folder, case, init)
            with target.with_suffix(".npz.part").open("wb") as stream:
                np.savez(stream, **rule)
            target.with_suffix(".npz.part").replace(target)
            record = {
                "case": case,
                "init": init,
                "weights": file_trials.fingerprint(target),
                "source": file_trials.fingerprint(path),
                "parameters": sum(w.size for w in prepared.weights),
                "updates": EPOCHS * len(data["valid"]) // BATCH,
                "losses": trace,
                "device": device,
                "torch": torch.__version__,
                "numpy": np.__version__,
            }
            target.with_suffix(".json").write_text(json.dumps(record, allow_nan=False) + "\n")
            print(f"{case} {init} {trace[0]:.7f} to {trace[-1]:.7f} in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--base", type=Path, default=scale_current.REFERENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--init", nargs="+", type=int, default=selection.INITS, choices=selection.INITS)
    parser.add_argument("--case", nargs="+", default=tuple(trust.LEARNED), choices=trust.LEARNED)
    args = parser.parse_args()
    for seed in args.init:
        fit_cases(seed, trust.base_file(seed, args.base), args.case, args.output, args.device)
