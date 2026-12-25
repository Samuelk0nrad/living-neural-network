# Does more training change how often the controller fails?

This is a **post hoc audit** of existing visits. We had seen the first training blocks and the fixed-file measurements when we chose these comparisons. An earlier reading of the first eight starts exchanged the model and body axes. The [audit](../../lab/continual/loop/stability.py) checks those labels and reports the first block separately so the correction is reproducible. It adds no training, controller changes, new visits or qualification criteria.

## What counts as a failure?

The [body adapter](../../lab/continual/wired.py) counts [raw drone](../../lab/worlds/drone.py) crashes on position or tilt limits, [cartpole](../../lab/worlds/cartpole.py) falls on angle or track limits and [quad](../../lab/worlds/quad.py) collisions. The event occurs when the limit is crossed. The simulator gives −1 on that tick and during the next 50 ticks of recovery if the visit lasts that long. The body then restarts. A late event still counts even if the restart falls outside the visit.

Every visit lasts 20 seconds. One visit can contain many failures. A visit with zero events gives evidence of uninterrupted control for that window. The records lack event times, so we cannot recover the time to first failure, mean time upright or longest flight. Reward includes recovery penalties and the quality of active control. A controller can earn more while failing more often. Reward and failures share observations and cannot serve as independent confirmations.

## Which comparisons are paired?

| Archive | Starts | Comparisons |
| --- | --- | --- |
| [Duration](duration-design.md) | 1070000–1070095 | Long against Short, Long Mixed against both, Long Visible against Long, Long Mixed against Long Visible |
| [Frequency](frequency-design.md) | 1100000–1100095 | Long against Short, Long Mixed against both, Long Changing against Long Mixed |
| [Duration files](duration-fixed-design.md) | 1090000–1090095 | Long Mixed against Long |
| [Frequency files](frequency-fixed-design.md) | 1120000–1120095 | Long Changing against Long Mixed |

Short at seed 1240 is [`r12-joint` in the viewer](../../lab/continual/loop/live_files.py). Long uses four times the training budget at each stage. The two schedules share a seed and have separate training histories. Long Visible, Long Mixed and Long Changing start from the same Long parent and add equal amounts of practice. The probability of a hidden goal change per practice life is 0%, 20% and 60% respectively. The comparisons describe behavior. Even a regression relative to the exact parent cannot identify a mechanism such as forgetting.

## How to read the intervals

The [training reader](../../lab/continual/loop/duration.py) verifies the files and axes for each seed. The [viewer reader](../../lab/continual/loop/installed.py) verifies file identities, starts, timing and matching conditions. Split by controller first, then select each named body. Within a block we subtract paired results on the same starts, bodies and motor delays. Average over eight starts, then equally over the included bodies and delays. Across the three counted bodies there are 48 visits per block and 576 per study for each controller. Primary reward separately uses all seven main bodies.

The [paired bootstrap](../../lab/continual/loop/statistics.py) draws twelve whole blocks with replacement 20,000 times using seed 12009. Report the 2.5th and 97.5th percentiles. Training blocks vary both the fit and starts. Viewer blocks vary only starts for frozen files from seed 1240. Shared fits between studies preclude treating the two sets of starts as independent retraining. The intervals are descriptive without a multiple-comparison correction. Counts of blocks where events and reward rise or fall together exclude ties.

Run the [tests](../../lab/tests/test_loop_stability.py) from the repository root with `.venv/bin/python -m unittest lab.tests.test_loop_stability`. The [report](../../lab/continual/loop/report.py) requires all twelve blocks in each study to produce the [results](stability.md).
