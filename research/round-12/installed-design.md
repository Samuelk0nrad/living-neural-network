# Which fixed files improve on both live references?

Recorded on 23 December 2026 after the twelve [online training comparisons](online-design.md) and early [goal study](utility-design.md) results, before visiting the 680000 series. The physics model won all twelve primary comparisons against Rank and lost all twelve after the hidden goal reversal. This prompted a separate check on the specific files a visitor can run. We included all five files from the first goal-study parent before the rest of that study finished. Scores on these new starts will not change the earlier decision criteria or the choice of files.

## Files and starts

| Study key | Live model | Training seed | Command interval |
| --- | --- | ---: | ---: |
| fit460 | `candidate` · installed default | 460 | 80 ms |
| rank | `r10-rank` · repeat ranking controller | 1020 | 80 ms |
| physics | `r12-joint` · physics and live practice | 1240 | 40 ms |
| parent | `r12-parent` · new physics and live practice fit | 201260 | 40 ms |
| visible | `r12-visible` · further visible practice | 201260 | 40 ms |
| fixed | `r12-fixed` · fixed hidden offsets in practice | 201260 | 40 ms |
| changing | `r12-changing` · changing hidden offsets in practice | 201260 | 40 ms |
| mixed | `r12-mixed` · less frequent changing offsets | 201260 | 40 ms |

Run all eight controllers on each of the 96 consecutive starts from 680000 to 680095. Split them in ascending order into twelve groups of eight. Each contrast pairs the same starts, anonymous wiring, body, simulation age and motor delay. Each visit opens a fresh state with frozen weights. The groups represent variation in new physical starts. There is only one installed file for each method. Twelve groups of starts cannot establish reliability across twelve training runs.

## Measurements

Run the viewer's pilot for 1,000 physical ticks of 20 ms per visit with ordinary motors and again with 40 ms delay. Keep the clock and proposal scheme of each actual controller. Fit 460 and Rank make 250 decisions on matching menus of alternating 19 and 21 options, each proposal multiplied by its largest absolute coordinate. Rank uses the predictor and learned weights for the 1020 repeat with relative ranking. The direct controllers make 500 decisions, issuing a command immediately and receiving a fresh packet halfway through every 80 ms frame. The first command keeps moving the body while the next readings arrive. These clocks differ in sensory access and computational work.

Save mean, first five seconds, last ten seconds, failure count and mean squared issued command for every native visit. Both real commands contribute to power on the faster clock. Keep hashes over the issued commands and over the two references' proposal menus in order, as little-endian 64-bit floats. Check that the menus agree across references and delays. The pilot scores each complete 80 ms frame. A fractional frame contributes in proportion to overlap at the early boundary.

Use the [same protected tests](confirmation.md) as the training cohorts. Include a 60 ms lag throughout and a 60 ms lag appearing at ten seconds, motor reversal with a matched unchanged visit, and the four generated families' center, ring and hidden reversal trials. Also score the moving target with truthful and center feedback. For generated goals each model receives endpoint feedback on its own command clock and scoring uses the underlying ticks. Enforce equal pre-intervention trajectories through the existing onset and unchanged-motor checks.

## How to read the result

The primary measure is mean 20-second reward on polar, arm, raw drone, cartpole, tracker, quad and rover, equally weighting the seven bodies and both delays. Report tray, crane, tanks and wheel separately. Compare each of the six new files with both references. Use all twelve contrasts in one Holm family. For each, report all twelve paired group differences, a two-sided percentile interval from 20,000 paired group resamples with seed 12009 and a one-sided exact sign test dropping exact ties. Require a positive mean and lower limit, at least ten wins and adjusted probability below 0.05.

Independently apply the historical vetoes against each reference. Require a positive mean and at least ten winning groups separately at each primary timing. Any increase in ordinary failures on raw drone, cartpole or quad vetoes a file. A negative mean and at least ten group losses on **any** of the 21 protected outcomes also veto it. These outcomes cover all eleven ordinary bodies, late tanks performance, ring, the advantage of matching feedback to the ring, the hidden reversal, the moving target and its truthful-feedback advantage, early and late recovery after motor reversal, and both 60 ms lag tests. The vetoes detect consistent losses. Passing them cannot demonstrate equivalence or safety.

The report's `both` field requires the primary and protected checks against each reference. A pass here would still require evidence across independent fits and the rest of the [recommendation criteria](confirmation.md). This comparison never changes the default.

## Reproduce

The [runner](../../lab/continual/loop/installed.py) records the viewer identifiers, exact file hashes including both components of Rank, measurement axes and results in `installed/visits.npz`. From the repository root, verify an existing archive by repeating every visit and comparing all saved values and fingerprints.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -m lab.continual.loop.installed --replay --jobs 8
.venv/bin/python -m unittest lab.tests.test_loop_installed
```

In a checkout without the measurement archive, use `--evaluate` in place of `--replay` to create it. Evaluation refuses to replace an existing archive.
