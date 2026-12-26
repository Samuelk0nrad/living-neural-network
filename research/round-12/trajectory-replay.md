# Can past visits help one model retain several skills?

[Starting checkpoint](practice.md) · [Implementation](../../lab/continual/loop/practice_replay.py) · [Tests](../../lab/tests/test_loop_practice_replay.py)

The arm score fell from 57 to two holds in the first stage of flight training. By the end of mixed flight training it was one. Reward practice on both arms and aircraft then recovered 40 holds in one preliminary run. The next question is whether successful visits from earlier checkpoints can help more than additional reward practice by itself.

## Motivation

[CLEAR](https://arxiv.org/abs/1811.11682) combines current experience, earlier trajectories and a loss for changing earlier behavior. [Kickstarting](https://arxiv.org/abs/1803.03835) uses teaching to accelerate a student's reinforcement learning on multiple tasks. These experiments motivate replay and teacher controls. They do not demonstrate that a single network can infer our anonymous motor and sensor mappings. We also have a local reason to distinguish recorded visits from a live teacher following a student. A frozen parent taking over after 64 student decisions held 17 of 80 public arm targets. Clearing the parent's memory at takeover increased this to 27. The parent acting from launch held 30. A teacher following the student can itself accumulate a poor estimate of the body.

## Protocol

We use two snapshots of the same model family. The older one is `long_run-1241` from the planar study. The recent one is `follow-mixed-a-practice`. Each acts from launch on the same simulated worlds. Both see their own observations, feedback, queued commands and consequences. Neither has a hand-written control law. A visit stays intact from first packet to last. The training code keeps both trajectories, including the actual commands and a mask for inactive periods where supported. It records the packet digest and the return of each visit.

The student starts from the recent snapshot. It acts in new worlds on each update and receives the ordinary differentiable reward objective. Separately, it can read a recorded trajectory and learn to issue the recorded actions from the corresponding histories. A demonstration uses its own recurrent state. Carry that state across the windows of the same visit and reset at the next launch. Combine gradients before clipping. At deployment the student receives no source, return, body identifier, switching signal, additional model or replay memory.

We compare four rows on the same on-policy training draws. All rows use eight lives per 48-packet window, 3,584 updates and a fresh optimizer, with 512 paired starts per shape available for replay. A cycle includes four windows apiece of 12-sensor flight, 38-sensor flight and planar flight, then two windows of arm practice. The loss coefficient on recorded commands is 0.5 when enabled.

| Row | Source of recorded visits |
|---|---|
| Plain | No replay gradient |
| Older | Earlier checkpoint throughout |
| Either | Alternate checkpoints by start index, independent of return |
| Better | Choose the higher average reward for each paired start, alternating on exact ties |

The last comparison changes both visit quality and the fraction drawn from each checkpoint. It cannot isolate those two effects. The recorded input lacks the final return, which is why the receipt also binds both return vectors and the selected indices. Using return to choose examples is training supervision. No future measurements enter the live policy.

## Checks before scoring

An independent review identified two problems with the first receipt format. Two different return assignments could have the same digest, and a short schedule could end halfway through a chosen visit. The current validator recomputes the selection using the individual returns and rejects a cut visit. CPU tests check the timing of the previous command, behavior on both sensor widths, zero-weight equality to ordinary practice, replay boundaries, absence of teacher gradients and archive checks. A 28-update CUDA run exercised the full four-shape cycle twice before the longer comparison. These checks cover implementation, not policy quality.

## First measured comparison

Results from one starting model and one set of practice draws, seed 2485000. Each flight column has 96 generated launches per width, in the order 12 / 38. Strict hover requires all 950 eligible samples. The arm column has 53 targets in two joint layouts. See [all flights](course-results.md) and [arm results](arm-replay.md).

| Training | Clear at 20 s | Strict hover | Stable seconds after 1 s | Arm holds |
|---|---:|---:|---:|---:|
| Reward alone | 86 / 88 | 8 / 11 | 14.28 / 14.51 | 25 |
| Earlier visits | 57 / 43 | 10 / 2 | 10.17 / 8.36 | 32 |
| Alternating sources | 73 / 61 | 20 / 5 | 12.76 / 10.52 | 23 |
| Higher return on that visit | 87 / 84 | 21 / 23 | 14.88 / 13.84 | 38 |

Choosing by return improved strict holds on both widths. More of the 38-reading flights made contact, and mean stable time there fell. The [longer reward-only continuation](practice.md) reached 40 arm holds under a different training budget. The earlier parent held 57. No result here demonstrates full retention.

## Which visits mattered?

The higher-return rule picked the older policy for four of 512 visits at each 3D width, 424 of 512 planar visits and 473 of 512 arm visits. The two older 3D demonstration sets averaged negative reward. On this data, choosing by return nearly selected one checkpoint per shape. It leaves open whether the pairing between start and source helped.

The next comparison shares the same earlier and recent checkpoints. Move the winning **source choice** one start forward within each batch. Use the demonstration from that source on the recipient's own start. This preserves the visit counts from each checkpoint in every update while breaking the choice for individual starts. A second control picks whichever checkpoint has higher total return on all recorded starts of the current shape. It alternates on exact ties. Compare both against reward only and the individual winner. Seeds 2485000, 2486000 and 2487000 vary practice and recording draws. The first is a repeat of two earlier rows. All three share the same starting weights. Keep the four-shape order, exposure, update count and deployment unchanged.

## Three practice draws with two selection controls

[All paired results and source counts](replay-choice.md) · [Arm details](arm-choices.md) · [Generated flight](course-results.md)

The pilot's higher-return arm result survived. On three practice draws, selecting by visit held 38, 33 and 29 of 106 targets versus 25, 9 and 6 with reward alone. Moving the source choice to the adjacent start gave 30, 17 and 23. The arm is still behind the earlier checkpoint's 57 holds. On the first draw the better hold count went with a worse mean arm reward and larger late distance.

The simpler pooled choice took the same source throughout each shape, based on its average training return. This chose the recent file for both spatial flight widths and the earlier file for the planar craft and the arm on all three draws. It beat reward alone in strict flight holds and time stable on each of the six draw-by-width comparisons. It beat the per-visit choice in five of six strict hold counts and five of six stable durations. It lost the arm hold comparison to the per-visit choice on two of three draws. Pooled selection uses a shape grouping during data collection. The controller never receives that grouping or a source label.

These draws share ancestors and test starts. The first is a repeat of the pilot for plain and per-visit training. Those two rows reproduced their parameter arrays exactly. The evidence supports keeping replay as a candidate, with different outcomes on arm control and hover. It gives little reason to add selection machinery at deployment.

Regenerate the paired results with `python -m lab.continual.loop.replay_analysis` from the repository root.
