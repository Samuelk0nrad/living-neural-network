# More generated experience with the original first block

**One block recreates the original 4,096 visits byte for byte.** The
[generator](../../lab/continual/attention/scale_data.py) adds fresh visits
in complete blocks. The first four blocks are identical whether we ask
for four or 32. For initialization 341, the 32-block check found
1,048,576 distinct first command coordinates in 1,048,576 comparisons.
This rules out duplicated training rows in that sample. The eight
comparisons within each visit still share a world and part of their history.

## Costs

| Blocks | Visits | Paired examples | Simulated commands | Packed data, MiB | Updates at 8 passes, batch 32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 32,768 | 229,376 | 28.875 | 8,192 |
| 4 | 16,384 | 131,072 | 917,504 | 115.5 | 32,768 |
| 8 | 32,768 | 262,144 | 1,835,008 | 231 | 65,536 |
| 16 | 65,536 | 524,288 | 3,670,016 | 462 | 131,072 |
| 32 | 131,072 | 1,048,576 | 7,340,032 | 924 | 262,144 |

Counts cover all four layouts. Each visit uses 32 commands on the main
path and three extra commands for each of eight two-step comparisons.
A command lasts 80 ms. Storage counts the packed float64 arrays with
eight past transitions. It excludes working memory, model parameters,
device transfers and optimizer state. The update column illustrates
the original schedule. With batch size B and P passes, the update
count is `4 × P × ceil(8192 × blocks / B)`.

## What stays the same

Each block has 1,024 visits per [layout](../../lab/continual/data.py).
Within each layout, each of four physics families gets 256 visits.
Half of each group has no additional motor delay. The rest have 40 ms.
The [original generator](./streams.md) supplies the actions, shifted
or reached goals, queued motor state and labels. Both branches share
one measured past and one goal. The recorded command competes with
zero. Both are held for two steps.

Block zero uses the original initialization. A positive block index
`b` uses the low 64 bits drawn from `SeedSequence(init, spawn_key=(b,))`
and the integer `init + b` above those bits. This makes later seeds
distinct within a fit. The original generator separates layout and
family streams. A resumed generation can jump directly to a block.
Changing the number of blocks cannot redraw earlier examples.

Longer histories can be packed, but the available prefix lengths
remain 3, 7, …, 31. More data here changes the number of worlds.
It cannot teach a 128-step memory from complete histories. The
[limits review](./limits.md) describes the separate effects of
trajectory length and of choosing a goal from the observed path.

## Arrays and shuffle

- `blocks(init, layout, *, start=0, count=1, history=8)` yields one
  `(packed, actions, target)` tuple at a time in block order. Each array
  starts with 8,192 rows, in visit order with the fork varying fastest.
- `dataset(init, layout, count, history=8)` concatenates the first
  `count` blocks of one layout. With S sensors, M motors and history H,
  each row has shapes `(H+1, 2S+M+2)`, `(2, M)` and `(2, 2, S+1)`.
- `schedule(init, blocks, passes, batch)` yields `(layout, indices)`
  for each optimizer step. Each pass independently shuffles every
  layout's complete rows and then shuffles the list of minibatches,
  matching [core.train](../../lab/continual/core.py). Every row is used
  once per pass, including partial final batches. Larger datasets
  preserve the examples but change the resulting shuffled order.

## Verification

The [tests](../../lab/tests/test_attention_scale_data.py) compare all
three arrays for every original layout against the Round 6 implementation.
They intercept the optimizer to compare actual row indices on every
update without training a model. The script below repeats the full
32-block uniqueness check, retaining only one scalar per example.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest lab.tests.test_attention_scale_data
.venv/bin/python - <<'PY'
import numpy as np
from lab.continual.attention import scale_data

first = np.empty((4, 32, scale_data.PAIRS))
for layout in range(4):
    for i, (_, action, _) in enumerate(scale_data.blocks(341, layout, count=32)):
        assert not action[:, 1].any()
        first[layout, i] = action[:, 0, 0]
for n in (1, 4, 8, 16, 32):
    sample = first[:, :n]
    assert np.unique(sample).size == sample.size
    print(n, sample.size)
PY
```
