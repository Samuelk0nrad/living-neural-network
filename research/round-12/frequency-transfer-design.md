# Does more practice with changing goals help on another simulator?

Recorded on 23 December before scoring this follow-up. The first fixed Long Mixed controller improved ordinary steering but fell short on the hidden reversal check against Rank. The [frequency comparison](frequency-design.md) asks what happens when hidden goal changes occur in 60% of training lives instead of 20%. Here we measure the trade-off on familiar external tasks with fresh starts. The original [duration transfer](duration-transfer-design.md) comparison keeps its own checkpoints, starts and results.

## What changes

Use the Short and Long parents and four continuations from each of the twelve paired training blocks, seeds 1240–1251. From each parent, Mixed trains with hidden goal changes in 20% of lives and Changing in 60%. Both receive 3,072 additional updates. Each file controls the body directly through one recurrent network. The change in frequency affects training only.

Run the [fourteen standard tasks](external-design.md) and [six larger tasks](unseen-design.md) separately. For block b starting at zero, use eight starts beginning at 1110000 + 8b and 1111000 + 8b respectively. Each controller sees the same starting worlds and shuffled wire orders at both zero and 40 ms motor delay. Each eight-second visit has 200 observations and commands. The controller receives original measurements and the preceding packet's native mean reward, initially zero. The external task stays fixed throughout the visit. This tests transfer of the training recipe. The [project comparison](frequency.md) measures adaptation to an actual goal reversal.

## What to compare

Use a mean over packets, starts and both delays. Average tasks within each domain and give domains equal weight within each suite. Report both delay scores, the equal-task mean and the domain means alongside the main result.

* Long Changing minus Short Changing tests the effect of longer initial training when both continuations use frequent changes.
* Long Changing minus Long Mixed measures the effect of changing the frequency after long training. Compare with Short Changing minus Short Mixed. Subtract the short effect from the long effect within each training block before resampling.
* Long Changing minus Long includes the additional practice itself. Long minus Short and Long Mixed minus Short Mixed measure the effect of longer initial training before the continuation and at the earlier 20% frequency.

Resample twelve whole paired block differences 20,000 times with seed 12009. Report the mean, central 95% interval and number of positive blocks. Each block combines a training run and its starts. The estimates are descriptive. A positive interaction can still mean both groups lost reward, so inspect the two component effects. The task families have been studied before and the result cannot establish transfer to physical hardware.

## Archive and replay

In the [pinned simulation environment](external-design.md), use its Python executable as `bench` and run from the project root.

```sh
"$bench" -m lab.continual.loop.duration_transfer --frequency --evaluate --resume --jobs 6
"$bench" -m lab.continual.loop.duration_transfer --frequency --replay --jobs 6
```

Add `--fits 1240` for one complete block. Each of the 24 files under `research/round-12/frequency-transfer/` holds all six controller identities for one suite and block. The validator checks the seed list, sources, task and timing information, scores and matching initial fingerprints across controllers and delays. Replay compares all scores, initial fingerprints and fingerprints of every issued command and measured reward. Omitting `--frequency` selects the original duration study.

[Transfer results](frequency-transfer.md) · [Evaluation code](../../lab/continual/loop/duration_transfer.py)
