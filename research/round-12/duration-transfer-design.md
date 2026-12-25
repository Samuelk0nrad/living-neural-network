# Does longer training with occasional goal changes transfer?

Recorded on 23 December before evaluating this combination in the external simulator. Longer practice improved steering in the first six [scaling blocks](capacity-design.md). The [goal study](utility-design.md) suggested a way to make the same network responsive to hidden preferences. Earlier transfer results were mixed. This follow-up uses fresh starts in two suites already studied. The task families are familiar to us.

## What stays the same

Take the six [duration study](duration-design.md) files for each of the twelve training seeds 1240–1251. Short and Long are frozen parents. Long had four times as many updates in each of physics, goal and online practice. Each parent also receives two matched 3,072-update continuations. Visible uses visible goals. Mixed includes hidden goal changes in 20% of training lives. The layout, width, command rate and inference code stay the same.

Use the [original 14 tasks](external-design.md) and [six larger tasks](unseen-design.md) in the same pinned Control Suite installation. Keep results separate. In zero-based block b, use the eight consecutive starts beginning at 1080000 + 8b and 1081000 + 8b respectively. Each controller visits each start with both zero and 40 ms motor delay. Each visit lasts eight seconds with 200 packets and 200 commands. This gives 96 starts per task per delay and 23,040 visits overall.

Use the existing wire adapter. The network receives anonymous shuffled measurements and the preceding packet's unmodified mean reward, initially zero. Every call updates the same recurrent state and issues a continuous motor command. The controller gets no simulator state, task or delay label, counterfactual, test-time weight update or additional proposal procedure.

## Comparing training histories

Average packet rewards over visits, starts and delays. Average tasks within each domain and give every domain equal weight within its suite. Keep the two motor delays, domain averages, task scores and an equal-task mean available for inspection.

* Long Mixed minus Short Mixed tests whether more experience helps after identical goal practice.
* Long Mixed minus Long Visible isolates the goal distribution after long training. Compare with Short Mixed minus Short Visible and take the difference of those two effects within each block.
* Long Mixed minus Long measures the value of the whole continuation. It includes extra training. Compare Long minus Short and Long Visible minus Short Visible to check the duration effect before and after the visible continuation.

Report descriptive 95% intervals by resampling the twelve paired block differences 20,000 times with seed 12009. Report the number of positive blocks. Each block pairs a training run with its own set of starts. A larger interaction can arise even when both goal effects are negative. Inspect the scores and component differences before interpreting it. These comparisons do not qualify a live default or establish transfer to real hardware.

## Reproduce

Use the [separate simulation environment](external-design.md). Set `bench` to its Python executable and run from the project root.

```sh
"$bench" -m lab.continual.loop.duration_transfer --evaluate --resume --jobs 6
"$bench" -m lab.continual.loop.duration_transfer --replay --jobs 6
```

Add `--fits 1240` to measure a single complete block. Each file in `research/round-12/duration-transfer/` holds one suite and one block, including all six source digests, the simulator versions, task and timing information, scores and fingerprints. Match starting physical states, wire permutations and first readings across controllers and delays. Replay checks every score, initial fingerprint and fingerprint of the complete command and reward sequences.

[Transfer results](duration-transfer.md) · [Evaluation code](../../lab/continual/loop/duration_transfer.py)
