# Round 4 · Learning physics across bodies

**Decision on 20 December 2026.** Pretrain one shared predictor on many
simulated bodies. Give it a new body and measure what it can do immediately,
what improves with experience, and what it forgets. When a failure appears,
first change how the shared network learns or what it experiences. A new
body-specific controller needs evidence that a general approach cannot
address the failure.

**First finding.** The model trained on sliding masses helped control a
jointed arm it had never encountered. On an arm with a hidden motor delay,
training on nearby delays helped even though every training delay differed
from the test value. Ordinary arm performance fell. The drone kept crashing.
These experiments establish a limited case of transfer between simulations.
No physical robot has been tested.

[Decisions](#why-change-direction) · [Protocol](protocol.md) ·
[Pilot tables](results.md) · [Timing follow-up](timing.md) ·
[Reproduce](#reproduce-the-experiments) · [Research tree](../TREE.md)

## Why change direction

The [annotated GitHub tag](https://github.com/Samuelk0nrad/living-neural-network/tree/pre-general-pretraining)
preserves commit `4a784341a90d9dd7ff21e40c65dc3152bab24851`. It includes
the controller sources, research notes, completed results and tracked
partial measurements. Private viewer lives, local caches and running
processes are outside the snapshot. Inspect it with
`git show pre-general-pretraining`.

The earlier [Stack](../branches/S1-stack.md) joins Eyes, Reflex2, Belief
and Steady. Keep it and the other controllers as baselines, diagnostics
and possible future sources of demonstrations. The original
[benchmark](../../lab/README.md#the-rules) still starts each core from scratch.
Stack passed a short integration check. Full validation and several
specialist comparisons were unfinished at the snapshot. The
[research tree](../TREE.md) distinguishes partial findings from finished runs.

| What we observed | Decision and reason |
|---|---|
| Restoring an old motor model prevented 53 of 67 early failures on unchanged motors and none after motor changes in [short copied launches](../round-3/flight-evidence.md#what-the-last-motor-model-could-still-do). | Pause specialist descendants. A local recovery rule can hide an assumption about the wiring. Train a model to infer action effects from recent observations. |
| A [saved life](../../lab/README.md#keep-a-life-between-sessions) can resume the same learner. A benchmark score or a flight replay lacks the full stream of commands and sensor readings. | Keep restart, scoring and pretraining separate. Build paired transitions directly in simulation. Never infer training labels from summary scores. |
| A fresh core must relearn the consequences of movement in each benchmark life. | Create a separate transfer experiment. Train all parameters of the new predictor, then compare scratch, frozen and continually updated copies under the same test budget. Preserve historical scores. |
| A learned generator can produce plausible sequences with a consistent error. | Begin with inexpensive procedural worlds whose parameters we can intervene on. Use independent evaluation code. Consider a learned generator once its responses can be checked against withheld trajectories and physical measurements. |
| A high predictive score can come from predicting that nothing moves. | Reverse a command on a copy of the exact state and check the predicted difference. Measure actual control and crashes separately. |

Three questions now guide the same experiment. **World modeling** asks
whether the same neural weights predict action effects in unfamiliar bodies.
**Experience generation and pretraining** asks which kinds of variation
improve transfer at equal data budgets. **Continual learning** asks when
recent experience warrants a lasting weight update. A future scaling study
must vary data volume separately. This pilot held it fixed.

## What runs today

1. [Generate experience](../../lab/transfer/generate.py). Select a sliding
   mass or a mass coupled by a spring to a passive payload with equal
   probability. Give each a random goal, placement, motor rotation and
   independently scrambled sensor and command axes. Sample commands uniformly
   in [−1, 1]². Save an initial observation and the resulting observation
   after every command, preserving the original command even when execution
   is delayed. There is no expert. Deterministic seeds regenerate the batches.
2. [Pretrain](../../lab/transfer/train.py) a [3,750-parameter network](../../lab/transfer/model.py)
   on 131,072 transitions per initialization and condition. Eight recent
   command and observation-change pairs form 32 inputs. A 96-unit tanh layer
   outputs six numbers describing a two-dimensional drift and a 2×2 local
   command response. This allows nonlinear dependence on history and assumes
   a locally affine effect of the candidate command. All weights and biases
   learn from prediction errors. The model never reads the simulator state,
   law, body name or wiring. A frozen model can still adjust through history.
3. [Evaluate](../../lab/transfer/evaluate.py) with the lab's own
   [arm and raw drone](../../lab/transfer/heldout.py), excluded from training.
   Replay, control and retention use separate data. The same planner tries
   25 generic commands and chooses the predicted reading nearest zero.
   No imagined result or opposite-action probe enters a real update.
   The pilot uses 100 ms of lookahead. The follow-up also tests 200 ms.

We supplied a two-channel target offset and an explicit goal of zero, a
fixed action grid and an exploration schedule. The network learns the
dynamics. Choosing a goal, discovering relevant sensors, arbitrary port
counts, raw vision, speech and long-term memory remain open. The raw drone
has no stabilizer and the experiment withholds attitude and spin. Its
target offset is divided by two in the native simulator. This is a harder
observation problem than the arm. Keep comparisons within each body.

### Training distribution

| Quantity | Per-episode sampling |
|---|---|
| Driven mass and payload mass | 0.7–1.5 kg and 0.4–1.4 kg |
| Viscous friction | 2–6 kg/s |
| Gravity projected onto the plane | −1.2 to +1.2 m/s² independently per axis |
| Wall elasticity | Restitution 0.1–0.9 at walls ±1.5 m from the origin |
| Spring if attached | 12–48 N/m |
| Full command force | 8–18 N independently per motor |
| Transport delay | Zero in the pilot. In the follow-up, either zero or one of 0, 40, 80, 120 and 160 ms |

Coefficient draws are uniform. The fixed-coefficient control uses midpoints
and retains both body types and the same random wiring. The delayed arm
adds exactly 100 ms to its native joint response. This tests an unseen
value inside the follow-up range. It says little about a new kind of
contact, an unobservable defect or delays far beyond that range.

## What changed our minds

**Pretraining helped on one family.** In the [pilot](results.md), the
pretrained network with online updates beat scratch on early arm control
in 24/24 cases and its frozen copy in 20/24. It beat fixed-coefficient
pretraining in only 11/24. The clear advantage belongs to prior experience.
The extra value of randomizing those specific parameters remains uncertain.
The motor discovery test had a median first hit at two seconds even from
scratch. Its resolution was too coarse to show faster discovery.

**The broad hypothesis failed.** The same approach lost to frozen weights
in 18/24 delayed-arm starts. The drone crashed 13.67 times per 20 seconds on
average against 9 with neutral commands. The predictor also forgot some of
its earlier skill. On the original simulated systems, mean prediction RMSE
rose from 0.0299 to 0.0522 after just 20 seconds of online arm control.
This measures prediction retention on a fresh source panel, with no claim
about long-term behavioral retention.

**Timing matters.** With 100 ms of delay, the queued previous command
determines the next observation. Even an ideal one-step predictor would
tie all 25 choices. We recorded a [second design](protocol.md#follow-up-decided-after-seeing-the-pilot)
before testing on fresh seeds. We varied both experience and planning
horizon without giving the model a delay flag or a new control layer.

In the [follow-up](timing.md), at the same two-step horizon and with online
updates, varied delays improved mean early reward by 0.156 on the delayed
arm. In the final ten seconds the gain was 0.410, with 21/24 paired wins.
Early reward on the ordinary arm fell by 0.097. Both directions held across
all three training seeds. On the delayed arm the frozen model still had
higher mean reward than the learning copy. The drone remained unstable.
These are development results on fresh trials of now-familiar test families.
The 24 trials share three trained initializations. A rerun checks
reproducibility and adds no independent evidence.

## How this could reach real hardware

The practical distinction is between uncertainty the network can infer
and a systematic error it has no evidence to correct. If different masses
produce observable differences, history may be enough. If every simulator
responds instantly, the learner can assign an effect to the wrong command.
More samples from that same setup preserve the mistake.

- [Peng and colleagues](https://arxiv.org/abs/1710.06537) demonstrated
  simulation-to-robot transfer for a pushing task with randomized dynamics.
  [Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) demonstrates
  adaptation on a physical quadruped without on-robot weight fine-tuning.
  These examples support testing fast adaptation through history separately
  from updating weights.
- [Waymo's training and evaluation system](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving/)
  and [generative simulator](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/)
  motivate controllable variations grounded in real observations. Our current
  generator uses equations. A future learned model could propose situations
  to test, with outcomes checked independently.
- [Kinetix](https://proceedings.iclr.cc/paper_files/paper/2025/hash/936ce22b767cf1a1496083e4725d3b21-Abstract-Conference.html)
  motivates cheap procedural diversity. [TD-MPC2](https://arxiv.org/abs/2310.16828)
  motivates testing shared predictors and planning across embodiments.
  Neither settles how much diversity our small network can use.

**Next decision.** Test longer context and slower weight updates separately,
keeping the frozen control. Use a held-out family for confirmation and a
return to a previous body to measure retained behavior. Advance only when
the new learner improves unfamiliar control without sacrificing the
ordinary cases or prior skills. Avoid a special delayed-arm branch.

For future logs, record time, episode, sensor readings before and after,
requested command, final bounded command sent, reward and port changes.
Keep measured actuator response, if available, separate from the requested
action. Log calibration and simulator provenance outside the network inputs.
For hardware, begin with passive timestamped measurements and disjoint
calibration and test traces. Validate predictions before any bounded
supervised trial. Leave physical interlocks independent of learned behavior.
These scripts have no hardware control path.

## Reproduce the experiments

Run from the repository root with the locked environment. The output
directory below is ignored. The pilot and timing runs each use up to three
CPU workers. The pilot also accepts `--jobs 1`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=lab/.cache/transfer/reproduction
uv run --locked -m lab.transfer --jobs 3 --weights "$out/weights" --output "$out/pilot.json"
uv run --locked -m lab.transfer.timing --output "$out/timing.json"
uv run --locked -m lab.transfer.report "$out/pilot.json" > "$out/results.md"
uv run --locked -m lab.transfer.report "$out/timing.json" > "$out/timing.md"
diff -u research/round-4/results.md "$out/results.md"
diff -u research/round-4/timing.md "$out/timing.md"
uv run --locked -m unittest discover -s lab/tests -p 'test_transfer*.py'
```

[Raw pilot](pilot.json) and [raw follow-up](timing.json) keep all paired
scores. One- and three-worker pilot runs produced byte-identical JSON and
all six matching parameter files here. Floating point libraries can differ
across machines. Compare per-seed outcomes if a rerun diverges. To reuse a
pretrained core, call `Predictor.load(path)` from `lab.transfer.model` on
`varied-0.npz` or its fixed counterpart. Each file holds the neural weights
only. A new lifetime starts with empty history and a fresh optimizer.
