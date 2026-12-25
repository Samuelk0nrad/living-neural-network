# Does choosing when to update memory help across training runs?

Recorded 23 December 2026 before running this replication. The [single-parent comparison](spare.md) motivated the choice of Metered. It performed well on the seven main bodies and lost substantial reward on some of the other four. Those development scores informed this choice. We will use twelve other starting networks and new physical starts. The [results](private-timing.md) will report every block.

## What stays the same

The network issues a command immediately after each real measurement. It can ask for extra updates to its own state before the next measurement. It reads no new observations during those updates. It cannot change the command it just issued. The world continues to move under normal motor timing and the next reading takes priority. All calls use the same recurrent weights. No module scores imaginary alternatives at deployment.

Start from the twelve physics-pretrained [online parents](online-design.md) 1240–1251. For each parent, take the exact [first action series](consequence-design.md) Practice schedule. Change only the clock to Metered and the price coefficient from 0 to 0.01. This keeps 101,640 parameters, 3,072 additional updates, 48 lives of 64 events per update, physical variety 4, every layout, optimizer settings and the random stream 930000 plus the training seed. The two continuations consume the same physical draws. Their actions can lead to different subsequent states. Training Metered can consume more computation per update.

During training the price is uniform on [0, 1] and fixed for a life. After each real command the network may spend up to two extra calls, using its current logit after each call. The [pilot protocol](spare-design.md) describes the sampling and approximate gradient through the discrete choice. There is no auxiliary prediction loss in either continuation. The cost applies to each additional call actually made.

## Twelve paired blocks

For each block use eight starts beginning at 720000 + 8 times the zero-based block index. The last is 720095. Hold the starts and noise streams fixed across treatments. Each of the seven main and four additional bodies runs at both zero and 40 ms motor lag for twenty seconds. Each life has 500 real packets at 40 ms intervals. Price is fixed at 0.25. Count every private call, including calls made after the last command, which cannot improve the recorded outcome.

| Controller or schedule | Weights | Private calls |
| --- | --- | --- |
| Metered | Metered | Requests from the current state, up to two after each real packet |
| Exchanged | Metered | Three assignments matching the exact frequencies of zero, one and two calls in every life and at each packet across lives |
| Shuffled | Metered | Shuffle each life's counts across time |
| Even | Metered | Spread each life's total as evenly as possible |
| Same age | Metered | Shuffle across lives at each instant |
| Zero, One, Two | Metered | The same fixed depth after each reading |
| Practice | First series Practice | Zero |
| Parent | Original online physics model | Zero |

Use the [ternary exchange](spare-exchange-design.md) for 64 rounds per randomization, starting separately from the original schedule each time. The random stream uses `[120906, training seed, body index, motor delay in ms, randomization index]` with zero-based indices. Each reassignment occurs separately for each body, delay and training block. Report the fraction of all entries that changed. These diagnostics need a complete measured schedule and cannot serve as online controllers.

## What would count as progress?

For each visit compute mean physical reward and **net reward**. Subtract 0.01 × 0.25 × the total private calls divided by 500 from the mean physical reward. The compulsory real packets are common to all controllers. Matching the private calls means the charges cancel for a life. The charge is a chosen reward cost per call. This experiment imposes a simulated deadline and does not measure wall-clock latency or actual energy.

The primary endpoint is net reward on the seven main bodies. Average the three exchanges **within** a visit before comparing. Weight starts, bodies and motor delays equally within a block. Compare Metered minus each of **Exchanged, Zero, One, Two and Practice** as one family of five one-sided comparisons. Apply the [paired criteria](confirmation.md) once across these five. Require a positive mean difference and a positive lower bound of the 95% percentile bootstrap interval, at least ten paired improvements out of twelve and a Holm-adjusted sign-test probability below 0.05. Resample paired training blocks 20,000 times with seed 12009. Report the number of improvements even when the criteria fail.

The four additional bodies, per-body and per-delay breakdowns, individual randomizations, other schedules, Parent comparison, raw reward, late reward, failures and call budgets are descriptive. A training block is the independent unit. The starts and assignments within a block share a controller. The twelve original parents and Practice checkpoints also appear in other Round 12 studies. Do not combine them as additional independent runs.

An advantage over Exchanged alone can reflect sensitivity to the order or clustering of writes. A gain over Zero alone could mean the controller learned to depend on those writes. Test both against fixed depths and against equal driving practice. Even passing all five comparisons cannot establish that the internal computation is planning, that the controller understands its uncertainty or that it generalizes to other bodies and prices.

## Reproduction and safeguards

Use the interpreters and environment from the [reproduction guide](reproduce.md). Metered training needs the physics and online parent files. Evaluation also needs the original first-series Practice files. No retraining of either reference is performed here. The NumPy evaluator can run independently of the training environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
"$gpu" -u -m lab.continual.loop.private_timing --train --resume
.venv/bin/python -u -m lab.continual.loop.private_timing --evaluate --resume --jobs 6
.venv/bin/python -u -m lab.continual.loop.private_timing --replay --jobs 6
```

Use `--fits 1240` for one complete block. The archive under `private-timing/` contains Metered files in `models/` and raw visits, counts for every packet and source identities in `trials/`. Validation checks training and source metadata, budgets and exact deterministic assignments. Each visit checks that it processed both real packets in every 80 ms cycle as well as every assigned private call.

Replay rebuilds all visits and compares the scores and count tables exactly. It also forces Metered's original requests to verify that the forced schedule reproduces the same behavior. Finally, it repeats Parent, Practice and the three fixed depths through the separate fixed-depth evaluation loop from the [random depth study](between-design.md). These loops share the simulator and recurrent implementation.
