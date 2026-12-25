# Transfer to an independent physics engine

Recorded on 23 December after the original timing results, before trying any policy in this benchmark. We inspected the public task names, shapes, control periods, model loading and action interface. We had results for the original experiments, five goal training blocks and many development pilots. The original task families have been visible throughout this project. A different physics implementation and different rewards give us another way to check if those improvements carry over.

## What stays outside training?

Use the [DeepMind Control Suite](https://arxiv.org/abs/1801.00690) implemented by [Google DeepMind](https://github.com/google-deepmind/dm_control) in MuJoCo. All its tasks, rewards, observations and rollouts are evaluation only. No controller receives a demonstration, a dynamics label, a task name or an update from this benchmark. The selection for the combined and scaled studies remains the one specified in the [action protocol](consequence-design.md). No policy can be chosen from this test for those runs.

Include every task in the pinned suite's benchmark list with at most twelve scalar observation elements, at most two motors, and a native control timestep that divides 40 ms. This keeps the interface size in reach of our existing models. It deliberately omits many harder, larger bodies.

| Domain | Included tasks |
| --- | --- |
| Acrobot | swingup, swingup_sparse |
| Ball in cup | catch |
| Cartpole | balance, balance_sparse, swingup, swingup_sparse |
| Finger | spin, turn_easy, turn_hard |
| Pendulum | swingup |
| Point mass | easy |
| Reacher | easy, hard |

The new engine includes familiar *types* of mechanism. Cartpole is the clearest example. These are new equations in the sense of using a different simulator and setup. They do not prove transfer to real equipment.

## One interface across the whole suite

Flatten the provided numerical observations. Permute the scalars and the motor connections independently once at the beginning of each life. The entire visit uses the same permutation. Every method gets the same layout for that start. No semantic feature conversion, normalization fitted to the test set, goal subtraction, task-specific reward or task-specific motor mapping is allowed. All motor ranges are the native −1 to +1. The input reward is the mean native reward since the preceding reading. The first reward is zero.

Each rollout lasts exactly eight seconds. Repeat each applied command over the necessary native integration intervals and average the native scalar rewards. Compare 0 and 40 ms motor lag. With lag the initial queued command is zero. Direct controllers receive a fresh packet and send a command every 40 ms. Rank uses its ordinary 80 ms schedule and is also tested every 40 ms, with its usual fixed total proposal budget per second. Include a stationary zero command and independent uniform commands every 40 ms. Reinitialize every world for every run. Compare fingerprints of initial physical states, packet layouts and observations. Compare actual issued commands and measured rewards on an independent replay.

## Pairing and interpretation

Use eight fresh starts starting at 820000 + 8 × training block, each time on all fourteen tasks and both delays. Use the same seeds across methods, including the fresh goal parents. Within each training block first average starts and delays by task, then tasks within a domain, then all seven domains equally. Rewards are in the native range from zero to one. A quiet body can do well in balance tasks. A random action can occasionally collect a sparse reward. This is a fixed physical duration with anonymous scalar inputs. Results are not directly comparable with published benchmark returns.

The original and goal studies use twelve paired training blocks. Form one family of seven contrasts. Compare the physics-first online model with direct online training, Rank, and stationary control. Compare Changing and Mixed each with Visible and with Rank. Apply the [original paired criteria](confirmation.md), including 20,000 resamples of the training blocks, sign tests and Holm adjustment over all seven contrasts. Inspect both motor delays, each domain and task, and the difference from stationary control. Report Rank at the faster rate separately. The velocity, sensor and reward conventions differ from those of our generator. A loss can indicate a poor observation convention, different goals, dynamics, or poor generalization. This design cannot assign the loss to any one of these causes.

Report all eight [capacity](capacity-design.md) blocks and all twelve [action](consequence-design.md) blocks as descriptive extensions. Reuse an identical baseline or short continuation rather than measuring it twice under different names. Do not mix the eight-block and twelve-block means. These are post hoc transfer tests. They cannot change any earlier recommendation criteria or qualify a deployed model.

## Reproduction

The [ordinary archive checks](reproduce.md) use the saved arrays and NumPy. Re-simulation needs a separate environment. We ran Python 3.12.16 on Linux x86-64 because the available labmaze binary package stopped at Python 3.12. The project still uses its existing Python environment. The optional [environment file](control-requirements.txt) records the versions from the benchmark. The suite can log a warning about the deprecated `settotalmass` compiler attribute while inspecting all task specifications. No model or task definition is modified to silence it.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
uv venv --python 3.12 lab/.cache/r12/control-reproduction
bench=lab/.cache/r12/control-reproduction/bin/python
uv pip install --only-binary=:all: --python "$bench" -r research/round-12/control-requirements.txt
export MUJOCO_GL=egl
"$bench" -m unittest -q lab.tests.test_loop_response_scale lab.tests.test_loop_external lab.tests.test_loop_crossed lab.tests.test_loop_unseen
"$bench" -m lab.continual.loop.external --replay --cases idle physics --fits 1240 --jobs 6
"$bench" -m lab.continual.loop.external --replay --jobs 6
```

The first replay is a subset. The second runs every comparison. The simulator uses no renderer during these tests. For new measurements in a checkout with the weight files and an empty external trial directory, run `--evaluate --resume` in place of `--replay`. Model files, simulator package versions, ordering of tasks, random seeds and time settings are checked on load. The replay compares each row, each initial fingerprint and each digest of the 200 command and reward pairs. Exact replay can depend on numerical libraries and CPU architecture.

The optional environment runs 17 tests, including the native feedback test skipped in the regular environment. With the recorded versions, the reacher task triggers a NumPy 2.5 deprecation warning in `dm_control/mujoco/index.py` when it assigns to an array's shape. The 17 tests pass with the simulator's normal warning settings. Treating every dependency warning as an exception stops this test. The project keeps the pinned packages for replay and does not suppress the warning.
