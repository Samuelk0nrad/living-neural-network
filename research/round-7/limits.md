# What would show that longer memory helps?

**Try 32 completed commands first.** Give the eight-command control and the longer model the same extended trajectories. Check whether older evidence changes *which action wins* on new worlds, then whether that improves live control. The current training examples contain at most 31 previous commands. Simply allocating 128 places would leave 87% of them empty on average.

This is a feasibility review and an audit of existing generated labels. No transformer was trained for this note.

## Why the short history is a serious baseline

The [default](../round-6/README.md) has 4,058 weights. It adapts a reward estimate from eight measured outcomes (640 ms). The [planner](../../lab/continual/command_interval.py) considers 19 or 21 commands, predicts each at 80 and 160 ms, executes 80 ms and measures again. Extending the past to 128 commands (10.24 s) leaves that forward horizon unchanged.

- [Six paired fits](../round-6/capacity.md) with 16 past commands gained 0.1762 on ring reward but lost 0.0974 on moving goals and 0.0653 under motor delay. History also changed parameter count. With eight commands and 12,410 weights, the wider model lost 0.0166 on the combined mean.
- [Extending only the reward fit](../round-6/reward-window.md) to 32 outcomes gained 0.3730 in ring feedback benefit, lost 0.2451 on moving reward and added 19 ordinary cart falls. Across [12 fresh fits](../round-6/history-results.md), adaptive history improved ordinary reward in 11 pairs but added 21 ordinary quad crashes.
- In [Ni et al., sections 5.1–5.2](https://arxiv.org/pdf/2307.03864#page=7), transformer agents recalled a cue across 1,500 steps in passive mazes, yet struggled at 250 steps when they had to learn the value of an early action. Their reinforcement learning setup differs from our supervised forecasts. The distinction matters here. Old evidence can help identify a body even when the labels still miss the consequences of acting.

## The data budget

The [generator](../../lab/continual/data.py), [fork collector](../../lab/continual/rank_training.py) and [training recipe](../../lab/continual/latency_training.py) give eight comparisons per world at prefix lengths 3, 7, …, 31. Their mean is 17. Each fork reuses one observed endpoint and simulates three more commands. Eight passes over 32,768 pairs in batches of 32 give 8,192 updates per fit.

| Generated paths × commands | Forks per path | Total simulated commands | Full H=32 | Full H=64 | Full H=128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 × 32, current | 8 | 229,376 | 0% | 0% | 0% |
| 1,024 × 128, same budget | 32 | 229,376 | 75% | 50% | 0% |
| 512 × 256, same budget | 64 | 229,376 | 87.5% | 75% | 50% |
| 4,096 × 160, fork only after 128 | 8 | 753,664 | 100% | 100% | 100% |

These are arithmetic alternatives, assuming four physics ticks per command, a fork every four eligible commands and unchanged two-step labels. The 512-path option has only 16 independent worlds per layout × family × delay, down from 128. The last option costs 3.29 times as much simulation and omits cold starts. Keep short prefixes in the mix. Match the actual paths, goals and fork positions across models. Separately report the cost of more world diversity.

A 10,000–50,000 weight model needs 40–200 kB of float32 weights. A conventional attention block of width 32 with a 4× feed-forward expansion uses 12,288 matrix weights before embeddings, biases, normalization and outputs. Two width-40 blocks use 38,400. The [project dependencies](../../pyproject.toml) cover the current NumPy implementation. A different training backend would need separate setup and timing.

At one token per transition and one prefix per pair, the eight passes process 8.39 million padded history slots at H=32 or 33.55 million at H=128. [Dense self-attention](https://arxiv.org/pdf/1706.03762#page=6) has 16 times as many pair positions at 128 as at 32. Flattening eight wires into separate tokens per step multiplies that term by another 64. These counts exclude branch duplication and do not predict elapsed time.

## Three shortcuts to rule out

**Hindsight goals.** The [goal sampler](../../lab/continual/diverse_training.py) places half the goals at a point visited on the recorded random path. Both [branches](../../lab/continual/reached_branches.py) see the same goal. For 46,046 of 196,608 development forks it comes from the future of the recorded branch. The recorded action can have helped create its own target.

| Target source | Forks | Recorded command beats zero on mean two-step reward |
| --- | ---: | ---: |
| Reached at or before the query | 52,258 | 46.73% |
| Reached at the first endpoint | 3,118 | 37.81% |
| Reached later than that | 42,928 | 62.60% |
| Independent shift or center | 98,304 | 49.01% |

The first endpoint in the second row always scores +1. Holding the command can make the second outcome worse. These are associations in generated supervision. They establish neither a causal effect on policy quality nor future information reaching the live controller. Retest ranking with independently sampled targets and two nonzero commands, since the planner must choose between many alternatives.

**Position and time.** Generated [readings](../../lab/continual/worlds.py) put positional errors first and shuffle auxiliary readings separately. [Public bodies](../../lab/continual/wired.py) shuffle across all sensors. Permute every scalar consistently across a visit, including commands and their inverse mapping. Check that corresponding forecasts agree. Test changing a wire mid-visit separately.

A [goal reversal](../../lab/continual/timed_goals.py) at 10 s occurs after 125 commands. A 128-slot validity mask then reveals the time through three empty slots. Only 122 of 250 decisions ever have full history. Even the last decision still sees four pre-switch transitions. In [POPGym, section 6](https://arxiv.org/pdf/2303.01859#page=9), adding elapsed time to a feed-forward policy nearly solved easy masked CartPole. Randomize switch times independently, include matched unchanged visits and compare against a short-history model given elapsed time.

**Future inputs.** Split complete worlds before extracting windows, keeping all forks and relabels together. Freeze the sampled goal. Alter future readings, rewards, unchosen branches and padding values. Current scores must stay fixed. A causal mask can still expose a same-token label. At choice time allow current readings, past completed transitions and a proposed command. The [second prediction](../../lab/continual/center_path.py) must use predicted first movement. Scoring actual next readings is useful only as an [offline reward diagnostic](../round-6/feedback-audit.md).

## Inexpensive tests that could change the decision

1. **Separate architecture from memory.** Compare the existing model, a roughly parameter-matched wider baseline, and the same small transformer trained at H=8 and H=32. Keep proposal vectors, calibration, update counts and targets paired. Mask older rewards and older motion separately at inference as sensitivity checks. Require a gain over the retrained short model before attributing anything to memory. Measure action regret against the best tested command on copied states, followed by full live visits. Actions change future inputs, a [known problem in sequential prediction](https://proceedings.mlr.press/v15/ross11a.html).
2. **Measure stale evidence.** Change one hidden property at a time, such as motor sign, goal or [actuation delay](../../lab/continual/timing_check.py). Separately lag only delivered rewards by one and four commands while scoring true contemporaneous outcomes. Keep sensor timing fixed. Compare the first 16 decisions after a change with later reward and no-change twins. Give neither model a switch flag or reset. Twins with identical inputs and proposals must agree until evidence arrives.
3. **Count failures and recovery.** Include zero commands. Keep downtime in reward, report first-failure survival, repeated failures per active second and survival for one second after relaunch. Mark truncated windows as censored. [Cart](../../lab/worlds/cartpole.py), [planar drone](../../lab/worlds/drone.py) and [quad](../../lab/worlds/quad.py) automatically restart after 50 down ticks. Surviving a relaunch demonstrates control after a simulator reset. To test unaided recovery, apply the same recoverable disturbance before failure.
4. **Measure real cost.** The [229.6 µs reference](../round-6/capacity.md) times warm choices on two sensors and motors. Report single-body wall-clock p50, p95, p99 and misses of the 80 ms deadline across layouts, including menu creation, memory updates, scoring and any device synchronization. Report training time and peak memory separately. Simulated 40 ms motor delay and inference latency measure different things.

Use paired fits as the unit of replication. Lock settings before fresh runs. A better checkpoint on the eleven known mechanisms supports a narrower claim than transfer to a sealed new mechanism. Frozen weights adapting within a visit also leave lifelong retention untested.

<details>
<summary>Reproduce the training-label audit from the repository root</summary>

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python - <<'PY'
import numpy as np
from lab.continual import latency_training as lt, reached_branches as rb
from lab.continual.data import LENGTH, SHAPES
from lab.continual.rank_training import PREFIXES

groups = {name: [] for name in ("past", "next", "later", "other")}
for init in range(340, 346):
    for layout, (sensors, motors) in enumerate(SHAPES):
        n = 1024
        rng = np.random.default_rng([init, 940, sensors, motors])
        ids = rng.permutation(n)[:n // 2]
        anchor = np.zeros(n, dtype=int)
        anchor[ids] = rng.integers(1, LENGTH + 1, len(ids))
        *_, rewards = rb.labelled(init, layout, n, 8, variant="future", ticks=4,
                                  delay_ticks=lt.delays(init, layout, n, "ends"))
        outcomes = rewards[:, LENGTH:].reshape(n, len(PREFIXES), 2, 2)
        ahead = anchor[:, None] - PREFIXES
        reached = anchor[:, None] > 0
        assert (outcomes[:, :, 0, 0][ahead == 1] == 1).all()
        win = outcomes[:, :, 0].mean(-1) > outcomes[:, :, 1].mean(-1)
        masks = ((ahead <= 0) & reached, ahead == 1, ahead > 1,
                 np.broadcast_to(~reached, win.shape))
        for name, mask in zip(groups, masks, strict=True):
            groups[name].append(win[mask])
for name, chunks in groups.items():
    wins = np.concatenate(chunks)
    print(name, len(wins), int(wins.sum()), f"{wins.mean():.2%}")
PY
```

</details>
