# Longer visits with the same two-step training examples

The [generator](../../lab/continual/attention/streams.py) can give several
models different windows on exactly the same experience. At 32 commands it
reproduces the four [Round 6 arrays](../../lab/continual/reached_branches.py)
and all three [packed training arrays](../../lab/continual/rank_training.py)
byte for byte. We checked all four layouts for each initialization from
340 to 345, using 1,024 visits per layout and eight past steps. This is a
data check. We trained no models for it.

## What stays matched

Each visit starts one of four generated worlds. A command lasts four
20 ms ticks. Within each family and layout, half the visits have an
unreported two-tick motor delay and half have none. Each branch inherits
the previous command still in flight. At every fourth command we compare
the recorded random action with zero, holding each for two steps.
The first random outcome also belongs to the continuing path. The other
three measurements stay on private copies, even at the last fork.

| Commands per visit | Visits per layout | Forks per visit | Forks with 128 completed transitions |
|---:|---:|---:|---:|
| 32 | 1,024 | 8 | 0 |
| 64 | 512 | 16 | 0 |
| 128 | 256 | 32 | 0 |
| 256 | 128 | 64 | 32 |

Across four layouts every row costs 229,376 simulated commands and
provides 32,768 paired examples. Longer visits have fewer independent
starting worlds. A comparison of memory sizes should reuse the **same
row** and the same raw arrays. Keep each whole visit together across
training and validation splits. See the [budget and confounds](./limits.md).

## Goals and causality

The default draws one [centered or shifted goal](../../lab/continual/goals.py)
per visit. For half the visits the [reached-goal rule](../../lab/continual/diverse_training.py)
replaces that goal with one sampled endpoint of the original path, chosen
uniformly from steps 1 through the visit length. It translates the first
one or two coordinates by the same amount at every time and on both
branches, then scores all outcomes relative to zero. A copied branch
can never supply the sampled endpoint.

This retrospective choice can depend on later commands. For a test with
goals independent of the path, pass `independent=True`. This retains
the original centered and shifted mix throughout and uses the same worlds,
delays and actions. With fixed initialization, layout and visit count,
shorter lengths then reproduce prefixes of longer ones. In the default
mode a change of length can change the goal and thus the readings and
rewards even for the common prefix.

## Using the arrays

`labelled(init, layout, n, length=32, *, independent=False)` accepts
layout indices 0 to 3, a positive visit count divisible by eight and a
positive length divisible by four. For length L, F = L / 4 forks, S
readings and M motors, each returned array starts with n visits.

| Array | Shape following n | Order |
|---|---|---|
| Observations | (L + 1, S) | Initial reading, then the recorded path |
| Actions | (L, M) | Commands sent on the recorded path |
| Endpoints | (F, 4, S) | Recorded action once and twice, then zero once and twice |
| Rewards | (L + 4F,) | Recorded rewards, then endpoint rewards in fork order |

`pack(arrays, history)` returns one row per visit and fork, with the
fork index varying fastest. The input has H history rows followed by
one query. A history row stores issued commands, motion divided by 0.1
and clipped to [−4, 4], resulting readings, observed reward and a validity
bit. Missing rows contain zeros. The query contains only current
readings in the sensor columns. Proposals have shape (2, M) and labels
have shape (2, 2, S + 1) per example. Each step's label gives the raw
change since the last reading on that branch, then its reward.

For long histories, pass `rows` to gather just the requested flat indices
in order, including duplicates. At length 256 and history 128 on layout 3,
the raw arrays occupy 4.0 MiB. Packing all 8,192 forks required about
140 MiB of additional peak allocations versus 1.4 MiB for a batch of
32, measured with Python's `tracemalloc` after generation. All 256
shuffled minibatches matched their corresponding full rows byte for byte.

## Reproduce the checks

The [tests](../../lab/tests/test_memory_streams.py) include a separate
one-tick physics replay, both goal rules, long windows across episode
boundaries, branch isolation and a change to future labels at a fixed goal.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest -v lab.tests.test_memory_streams
.venv/bin/python - <<'PY'
import tracemalloc
import numpy as np
from lab.continual import latency_training, rank_training, reached_branches
from lab.continual.attention import streams

def identical(xs, ys):
    for x, y in zip(xs, ys, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()

for init in range(340, 346):
    for layout in range(4):
        delays = latency_training.delays(init, layout, 1024, "ends")
        ref = reached_branches.labelled(init, layout, 1024, 8, variant="future", ticks=4, delay_ticks=delays)
        raw = streams.labelled(init, layout, 1024)
        identical(raw, ref)
        identical(streams.pack(raw, 8), rank_training.pack_branches(*ref, 8, zero=True))

raw = streams.labelled(340, 3, 128, 256)
indices = np.random.default_rng(340).permutation(8192).reshape(-1, 32)
for rows in (None, indices[0]):
    tracemalloc.start()
    result = streams.pack(raw, 128, rows=rows)
    print(len(result[0]), "rows, peak MiB", tracemalloc.get_traced_memory()[1] / 2**20)
    tracemalloc.stop()
    if rows is None:
        full = result
for rows in indices:
    identical(streams.pack(raw, 128, rows=rows), (x[rows] for x in full))
PY
```
