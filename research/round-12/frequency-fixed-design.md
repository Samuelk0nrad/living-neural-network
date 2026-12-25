# Will more frequent hidden changes help the installed controller?

Recorded on 23 December before evaluating starts 1120000–1120095. We saw the [previous fixed-file measurements](duration-fixed.md) during replay. Long Mixed scored 0.4772 after a hidden goal reversal, compared with 0.5191 for Rank. Its ten losses across twelve groups triggered the existing veto. The [frequency comparison](frequency-design.md) nominated **Long Changing, training seed 1240** for a fresh test. The previous result remains in the record.

## What stays fixed?

Use the [same evaluator and decision rules](duration-fixed-design.md) as before. Compare the following five files on 96 new physical starts. Keep the weights fixed and reset each controller's memory on every visit.

| Controller | Viewer key | Training seed | Command interval |
| --- | --- | ---: | ---: |
| Fit 460 | `candidate` | 460 | 80 ms |
| Rank | `r10-rank` | 1020 | 80 ms |
| Changing | `r12-changing` | 201260 | 40 ms |
| Long Mixed | `r12-long-mixed` | 1240 | 40 ms |
| Long Changing | `r12-long-changing` | 1240 | 40 ms |

Long Mixed and Long Changing start from the same longer-trained parent. They train for another 3,072 updates with hidden changes in 20% and 60% of lives respectively. The earlier Changing file has a different training history. Report Long Changing minus each of these two files for ordinary control and for the final ten seconds after reversal. These comparisons are descriptive.

## How is qualification decided?

Pair every file on identical starts, bodies, wiring and motor delays. Group consecutive starts into twelve blocks of eight. Each contrast averages 20 seconds of control over the seven primary bodies at 0 and 40 ms lag. Use the same one-sided exact sign tests, Holm adjustment over all six comparisons against the two references and 20,000 paired block resamples with seed 12009. Require positive mean and lower 95% limit, at least ten improving groups and adjusted p below 0.05.

Against **each** reference require positive mean and at least ten wins at each delay separately. Veto an increase in ordinary failures on any counted body or a negative mean with at least ten losses on any of the [21 protected outcomes](confirmation.md), including reversal. Report the reversal differences even if they fall short of the veto threshold. Only Long Changing is nominated. The intervals measure variation in new physical starts for fixed files. [Independent training runs](frequency.md) test whether gains repeat across networks. This comparison never changes the default.

## Reproduce

The [runner](../../lab/continual/loop/frequency_fixed.py) checks checkpoint identities, training provenance of both longer-trained files, the model arrays loaded in the viewer, command timing and exact action and menu fingerprints. In a clean training checkout without `frequency-fixed/visits.npz`, use `--evaluate` to create the archive. To verify an existing archive, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -m lab.continual.loop.frequency_fixed --replay --jobs 8
.venv/bin/python -m unittest lab.tests.test_loop_frequency_fixed lab.tests.test_loop_duration_fixed lab.tests.test_loop_installed
```

[Fixed-file results](frequency-fixed.md) · [Earlier file comparison](duration-fixed.md) · [Viewer](live.md)
