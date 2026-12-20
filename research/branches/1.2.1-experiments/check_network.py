"""Check the NumPy forward pass against what the network is known to do: classify photographs.

Runs the whole of SqueezeNet 1.1 (read straight from the .pth file with convert.load; the
layers after fire5 and the classifier exist only here) on a few photographs and prints the
five most likely ImageNet classes. If the layout of the weights or the convolutions were
wrong, the answers would be nonsense.

    uv run --with pillow python research/branches/1.2.1-experiments/check_network.py squeezenet1_1.pth imagenet_classes.txt photo.jpg ...
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[3]))
from convert import load  # noqa: E402

from lab.brains.eyes import MEAN, STD, _conv, _maxpool  # noqa: E402

state = load(sys.argv[1])
labels = open(sys.argv[2]).read().splitlines()


def mat(key):
    w = state[key + ".weight"]
    return w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0]).astype(np.float32), state[key + ".bias"].astype(np.float32)


def fire(x, i):
    s = np.maximum(_conv(x, *mat(f"features.{i}.squeeze")), 0)
    return np.concatenate([np.maximum(_conv(s, *mat(f"features.{i}.expand1x1")), 0), np.maximum(_conv(s, *mat(f"features.{i}.expand3x3"), pad=1), 0)], 2)


for path in sys.argv[3:]:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((224, 224))
    x = ((np.asarray(img, np.float32) / 255 - MEAN) / STD).astype(np.float32)
    x = _maxpool(np.maximum(_conv(x, *mat("features.0"), stride=2), 0))
    x = _maxpool(fire(fire(x, 3), 4))
    x = _maxpool(fire(fire(x, 6), 7))
    for i in (9, 10, 11, 12):
        x = fire(x, i)
    logits = np.maximum(_conv(x, *mat("classifier.1")), 0).mean((0, 1))  # dropout is off at test time
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p)[:5]
    print(Path(path).name, ", ".join(f"{labels[k]} {p[k]:.2f}" for k in top))
