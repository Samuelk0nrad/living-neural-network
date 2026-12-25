# Does a motor warm-up help in a second simulator?

Recorded on 24 December before collecting these measurements. We had already studied both MuJoCo suites with other training schedules. The starting states and wire permutations for this comparison are fresh. We checked replay outside the study on Reacher hard and Manipulator bring ball using two existing controls.

## What goes into the simulator

Take all six [training schedules](warmup-design.md) for seeds 1240–1251. Use only the final checkpoint after 2,048 physics updates, 6,144 goal updates and 3,072 online updates. Use each file’s 101,640 parameters unchanged for both suites. The network starts each visit with empty recurrent memory. Its memory changes as it acts. No visit supplies training data or selects a checkpoint.

Use the existing [Control Suite adapter](external-design.md) and its pinned simulation environment. For zero-based block `b = seed − 1240`, take eight consecutive starting draws from each row.

| Suite | Tasks | Domains | First draw |
| --- | ---: | ---: | --- |
| [Standard](external-design.md) | 14 | 7 | 1160000 + 8b |
| [Larger bodies](unseen-design.md) | 6 | 4 | 1161000 + 8b |

For each task and draw, pair the initial physical state, sensor and motor permutations and first readings across all six controllers and both motor delays. Each visit lasts eight seconds. Every 40 ms the controller receives anonymous readings and the preceding packet's mean native reward, initially zero. It issues one continuous command. Apply it immediately or after 40 ms. The delayed queue starts with a zero command. This gives 200 commands per visit, 96 paired starts per task per delay and 23,040 visits across the two suites.

## Paired comparisons

Within each block, average the 200 packet rewards, eight starts and two delays for each task. Average tasks within a domain, then give each domain equal weight within its suite. Keep the two suites separate. Also report equal-task means, each delay, first and last four seconds, mean squared issued command, each domain and each task.

| Difference | Question |
| --- | --- |
| Motor warm-up − Immediate joint | Does updating only the motor row for 512 steps help after the full schedule? |
| Gradual release − Immediate joint | Does raising the learning rate of the protected weights gradually help? |
| Immediate joint − Sequential | Does continuing local forecasts during goal learning help? |
| Warm-up + rehearsal − Joint + rehearsal | Does warm-up help when both schedules include physics rehearsal? |
| Joint + rehearsal − Immediate joint | Does rehearsal help after immediate joint learning? |
| Warm-up + rehearsal − Motor warm-up | Does rehearsal help after warm-up? |
| Warm-up + rehearsal − Immediate joint | What is the combined change from both interventions? |

The interaction is the rehearsal effect after warm-up minus the rehearsal effect after immediate joint learning. Compute this difference inside each block. A positive interaction can mean that rehearsal hurts less after warm-up. Check the component effects before interpreting the sign. Rehearsal adds computation, and warm-up reduces the number of updates to the protected weights.

For all eight differences, report the mean, the number of positive blocks and the 2.5th and 97.5th percentiles of 20,000 paired block resamples with seed 12009. Each block contains one training seed and its own starts. Count domains and tasks with positive mean differences, and show the range of scores for each difference when omitting one domain at a time. These counts describe the spread of a result. They do not increase the number of independent training seeds.

A high average can come from one task. Staying still can earn balance reward and a few successes can change a sparse score. The portable summary also records the fraction of visits with any positive packet reward for each task. Tiny positive rewards count. The larger suite changes mechanics, goals and interface sizes together. These descriptive comparisons cannot identify which change matters, establish performance on hardware or qualify a controller for deployment. The [project-body tests](warm-measurements.md) have their own criteria.

## Reproduction

Use the [separate simulation environment](external-design.md) from the repository root. Set `bench` to its Python executable. With archived results, replay both suites and compare every score, initial fingerprint and fingerprint of the complete command and reward sequences.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. MUJOCO_GL=egl
"$bench" -m lab.continual.loop.warm_transfer --replay --jobs 2
```

For fresh measurements, replace `--replay` with `--evaluate --resume`. Add `--fits 1240` to restrict either command to one seed. The [evaluator](../../lab/continual/loop/warm_transfer.py) saves one file per suite and training seed under `research/round-12/warm-transfer/`. Resume validates existing files against the six online checkpoint digests, starts, simulator versions, task list, timing, scores and matched initial fingerprints. The complete inventory contains 24 files. Validation and reporting from those files use NumPy without starting the simulator.
