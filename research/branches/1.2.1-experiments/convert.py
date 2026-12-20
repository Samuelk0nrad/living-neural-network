"""Convert torchvision's SqueezeNet 1.1 weights (a PyTorch .pth file) to a NumPy .npz, by hand.

No PyTorch needed: a .pth file is a zip holding a pickle (data.pkl) that names tensors, and
one raw little-endian file per storage (data/<key>). The pickle is read with an Unpickler
that rebuilds each tensor as a NumPy array instead of a torch tensor.

    curl -L -o squeezenet1_1.pth https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth
    uv run python research/branches/1.2.1-experiments/convert.py squeezenet1_1.pth lab/brains/weights/squeezenet1_1.npz

Only the layers up to fire block 5 (torchvision's `features.0` .. `features.7`) are kept:
the early part of the network that this branch taps. Weights stay float32, in PyTorch's
layout (out, in, kh, kw).
"""

import argparse
import collections
import hashlib
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64}
KEEP = ("features.0.", "features.3.", "features.4.", "features.6.", "features.7.")
SOURCE_SHA256 = "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b"


def load(path):
    """This converter accepts only the specific public SqueezeNet checkpoint."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("unexpected SqueezeNet file, check the source and download")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return _tensors(zf)


def _tensors(zf):
    root = zf.namelist()[0].split("/")[0]

    def storage(kind, key):
        raw = zf.read(f"{root}/data/{key}")
        return np.frombuffer(raw, dtype=DTYPES[kind])

    def rebuild(store, offset, size, stride, *rest):
        size, stride = tuple(size), tuple(stride)
        itemsize = store.dtype.itemsize
        return np.ndarray(size, dtype=store.dtype, buffer=store, offset=offset * itemsize,
                          strides=tuple(s * itemsize for s in stride)).copy()

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch" and name.endswith("Storage"):
                return name
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"refused: {module}.{name}")

        def persistent_load(self, pid):
            _, kind, key, _, _ = pid  # ('storage', kind, key, location, numel)
            return storage(kind, key)

    with zf.open(f"{root}/data.pkl") as f:
        return Reader(f).load()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check", action="store_true", help="compare every array without writing the archive")
    args = parser.parse_args()
    state = load(args.source)
    kept = {k.replace(".", "_"): v for k, v in state.items() if k.startswith(KEEP)}
    if args.check:
        with np.load(args.archive, allow_pickle=False) as arrays:
            if set(kept) != set(arrays):
                raise ValueError("the archive has missing or extra tensors")
            for name, value in kept.items():
                np.testing.assert_array_equal(value, arrays[name], strict=True, err_msg=name)
        print(f"Verified {len(kept)} tensors ({sum(v.nbytes for v in kept.values())} bytes) in {args.archive}")
    else:
        np.savez(args.archive, **kept)
        print(f"Saved {len(kept)} tensors to {args.archive}")
