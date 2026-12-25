# Does longer training improve the controller in the viewer?

Recorded on 23 December before evaluating the 1090000 series. The [training comparison](duration-design.md) nominated **Long Mixed, training seed 1240**. We chose the first training seed before seeing the combined controller. The earlier [installed comparison](installed-design.md) remains unchanged.

## Files and starts

| Controller | Viewer key | Training seed | Command interval |
| --- | --- | ---: | ---: |
| Fit 460 | `candidate` | 460 | 80 ms |
| Rank | `r10-rank` | 1020 | 80 ms |
| Mixed | `r12-mixed` | 201260 | 40 ms |
| Long | `r12-long` | 1240 | 40 ms |
| Long Mixed | `r12-long-mixed` | 1240 | 40 ms |

Use the 96 consecutive physical starts 1090000–1090095 in twelve groups of eight. Each controller gets the same starts, wiring, motor delays and bodies. Open a fresh state on each visit and keep the weights fixed. Rank and Fit 460 use the same proposals in the same order. The three direct controllers issue one continuous command with every sensor packet. They receive twice as many readings as the references. This comparison measures the actual viewer configurations.

Use the [original evaluator](../../lab/continual/loop/installed.py) to check both Rank files, the other checkpoint hashes, the viewer's command clock, all menu and command fingerprints, the unchanged motor control and matching histories before the new delay. Check both new files against the [training records](../../lab/continual/loop/duration.py), including their predecessors and the exact arrays the viewer loaded. Replay every visit and require identical scores and fingerprints.

## Decision rule

Use the same 20-second measurements and [protected outcomes](confirmation.md) as the first installed comparison. Compare each of Mixed, Long and Long Mixed against Fit 460 and Rank. The primary score weights seven bodies and both delays equally. Adjust the six one-sided exact sign tests as one Holm family. A positive mean, positive lower end of the paired 95% interval, at least ten improving groups and adjusted p below 0.05 are required against each reference. Resample whole groups 20,000 times with seed 12009.

Require a positive mean and at least ten wins separately with ordinary and 40 ms delayed motors. Veto an increase in ordinary failures on raw drone, cartpole or quad. A negative mean and ten or more losses on any of the 21 protected outcomes also veto the file. Only Long Mixed is eligible for the new recommendation. A pass here needs separate confirmation [across trained networks](duration-design.md). The default stays unchanged.

Show Long Mixed minus Mixed and Long Mixed minus Long on ordinary control and on the ten seconds following a hidden goal reversal. These four comparisons are descriptive. Long is the exact parent. The earlier Mixed uses another training seed and the comparison includes differences in its training history. The grouped intervals here measure uncertainty across physical starts for fixed files.

## Reproduce

The [runner](../../lab/continual/loop/duration_fixed.py) uses `duration-fixed/visits.npz` and refuses to replace it. In a clean training checkout without those records, use `--evaluate` to create them. To verify the saved measurements from the repository root, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -m lab.continual.loop.duration_fixed --replay --jobs 8
.venv/bin/python -m unittest lab.tests.test_loop_duration_fixed lab.tests.test_loop_installed
```

[Fixed-file results](duration-fixed.md) · [Independent results](duration.md) · [Viewer](live.md)
