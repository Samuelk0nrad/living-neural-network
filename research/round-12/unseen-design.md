# Held-out transfer to larger simulated bodies

Recorded 23 December before scoring these six tasks. The [first external test](external-design.md) used 14 tasks with up to 12 scalar sensors and two motors. Its results informed the later training experiments. The six tasks here were held out completely from pilot design. Only the interface dimensions and time steps were inspected for selection. Two visits outside the study seeds were timed on Cheetah run and Manipulator bring ball without examining reward. The training choices must be fixed before scoring this suite.

## Selection by clock

Start with every benchmark in the pinned [DeepMind Control Suite](https://github.com/google-deepmind/dm_control). Remove the 14 tasks in the original comparison. Keep every remaining task whose native control interval divides 40 ms exactly. Check that the selected tasks and interfaces match this table before evaluation or replay.

| Domain | Task | Scalar readings | Motors | Native interval | Native steps per packet |
| --- | --- | ---: | ---: | ---: | ---: |
| Cheetah | Run | 17 | 6 | 10 ms | 4 |
| Fish | Upright | 21 | 5 | 40 ms | 1 |
| Fish | Swim | 24 | 5 | 40 ms | 1 |
| Hopper | Stand | 15 | 4 | 20 ms | 2 |
| Hopper | Hop | 15 | 4 | 20 ms | 2 |
| Manipulator | Bring ball | 44 | 5 | 10 ms | 4 |

The other benchmarks use 25 or 30 ms intervals. Including them would change the experiment's sensor or motor timing. The six selected tasks test more inputs, more motors and unfamiliar physical systems together. A failure cannot be attributed to any one of these changes. These are simulated systems. Success does not establish that the controller can drive a physical robot.

## Matched trials

Use the same frozen neural weights for every task within each training block. Include Direct, Physics, [Equal](equal-design.md), [Visible, Changing and Mixed](utility-design.md), and the three feedback experiments Affine, Sparse and Varied. Include both zero commands and independent uniform commands. No adaptation of weights, task-specific conversion, retraining or model selection uses these visits. The recurrent state starts empty and can change throughout a visit.

Use twelve blocks 1240–1251. Block number *b* from zero through eleven uses eight consecutive starts beginning at 860000 + 8 × *b*. The same physical starts and anonymous sensor and motor permutations apply across methods and delays. Keep the [original flat interface](external-design.md). The controller receives the unnormalized scalar readings in shuffled order and the preceding packet's native mean reward. The initial reward message is zero. No task, sensor, action or delay labels enter the model.

Every visit lasts eight seconds. Issue one command every 40 ms, with either zero or 40 ms motor delay. The delayed queue starts at zero. Repeat each applied command over the exact number of native steps listed above. The controller gets 200 observations and issues 200 commands, including the final command that can remain queued at the end of a delayed visit. Each method therefore faces 96 paired starts per task at each lag, or 1,152 visits across all tasks and lags.

## Interpretation

The primary score averages reward over the visit, starts and delays, then averages tasks within a domain, and finally weights each domain equally. Show an equal-task mean as a sensitivity check, separate delay scores, early and late halves, mean squared issued command, all domain and task scores, and the share of visits on which any 40 ms reward was positive. A small positive reward need not indicate success. Compare with zero commands because staying still can already earn reward.

The report also shows each task's average total per visit and the difference from idle. The packet total sums 200 interval rewards. The native total sums 200, 400 or 800 underlying rewards depending on the task. Because every interval in one task has the same number of native steps, these totals can be recovered from the eight-second mean. Compare native totals within a task only.

Compare Physics and Equal with Direct, Changing and Mixed with Visible, and each of Affine, Sparse and Varied with Mixed. Show every method against zero and random commands. For each comparison, resample entire paired blocks 20,000 times with seed 12009 and report the mean difference, central 95% interval and number of positive blocks. Each block pairs a training run with its own set of starts. These descriptive intervals reflect both sources of variation and reuse some of the same controllers. They do not qualify a new deployment or make independent claims about every possible body.

## Archive and replay

Use the [separate simulation environment](external-design.md) from the repository root. Set `bench` to that environment's Python interpreter. The first command is for new measurements. The second repeats the saved measurements and verifies their exact content.

```sh
"$bench" -m lab.continual.loop.unseen --evaluate --resume --jobs 6
"$bench" -m lab.continual.loop.unseen --replay --jobs 6
```

Add `--fits 1240 --cases idle physics` to check a subset. Each file in `research/round-12/unseen/trials` records the method, model identity, block, seeds, clock, wire counts, software versions, task names and scores. The initial fingerprint covers the complete initial physical state, both wire permutations and the first readings. A second fingerprint covers all issued commands and measured packet rewards in order. The report checks initial fingerprints across methods and both motor delays. Replay checks both fingerprints and every recorded score.

[Held-out measurements](unseen.md)
