# Round 11 in Live 3D

The colored body uses a Round 11 proposal method. The ghost runs the reference model for that comparison. Both use the same frozen predictor and ranking weights, the same physics, motor wiring and starting conditions. They make their own decisions every 80 ms. Once their actions diverge, the two runs also have different histories.

## Compare the proposals with Rank

These run the first scheduled fit (1020) on the first new start (210000). Each link stops at 20 simulated seconds. The viewer’s regular default remains Fit 460.

- [Direct on the rover](http://127.0.0.1:8770/live.html?body=rover&model=r11-direct-select&reference=r10-rank&seed=210000&stop=1) draws new commands from recent actions, feedback records and private noise.
- [Refinement on the delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r11-refine-slope&reference=r10-rank&seed=210000&delay=40&stop=1) estimates a direction of improvement from the scores of nine probes. The motors respond 40 ms late.
- [Hybrid on the quadcopter](http://127.0.0.1:8770/live.html?body=quad&model=r11-hybrid-utility&reference=r10-rank&seed=210000&stop=1) learns how to propose new commands using both the recent record and predictions for those probes.
- [Direct alone on the delayed tracker](http://127.0.0.1:8770/live.html?body=tracker&model=r11-solo&reference=r10-rank&seed=210000&delay=40&stop=1) keeps only the zero command, then generates all 18 or 20 other directions. The motors respond 40 ms late.

## Compare the longer training targets

The ghost now uses the same generator architecture trained on the original 160 ms outcome. Both sides use fit 1020, the telescoping arm, 40 ms motor delay and the first follow-up start (230000). We chose this body after seeing a large effect on it in the [follow-up](horizon.md). The first start is an example, and the report covers all 96.

- [Direct · Hold](http://127.0.0.1:8770/live.html?body=polar&model=r11-hold-direct-select&reference=r11-direct-select&seed=230000&delay=40&stop=1) and [Hybrid · Hold](http://127.0.0.1:8770/live.html?body=polar&model=r11-hold-hybrid-utility&reference=r11-hybrid-utility&seed=230000&delay=40&stop=1) learned from repeating the same command for the whole 640 ms.
- [Direct · Release](http://127.0.0.1:8770/live.html?body=polar&model=r11-release-direct-select&reference=r11-direct-select&seed=230000&delay=40&stop=1) and [Hybrid · Release](http://127.0.0.1:8770/live.html?body=polar&model=r11-release-hybrid-utility&reference=r11-hybrid-utility&seed=230000&delay=40&stop=1) learned from 160 ms of action followed by 480 ms of zero input. The simulator still measures what happens while the body moves under its existing momentum.

These instructions apply only while collecting training labels. In the viewer, every model chooses freely every 80 ms. Try pausing during a change of direction and compare how strongly each model drives the arm.

## What should the final scores be?

These are the mean rewards after 250 decisions, rounded to five decimal places. They apply to the links above with no manual changes. The ghost in the first four runs is Rank. In the last four it is the corresponding original generator.

| Colored controller | Body | Delay | Colored | Ghost |
| --- | --- | ---: | ---: | ---: |
| Direct | Rover | 0 ms | 0.34350 | 0.31227 |
| Refinement | Reaching arm | 40 ms | 0.26511 | 0.19666 |
| Hybrid | Quadcopter | 0 ms | −0.63840 | −0.61001 |
| Direct alone | Tracker | 40 ms | 0.74636 | 0.74282 |
| Direct · Hold | Telescoping arm | 40 ms | 0.04216 | 0.06237 |
| Hybrid · Hold | Telescoping arm | 40 ms | 0.24131 | −0.13620 |
| Direct · Release | Telescoping arm | 40 ms | 0.14087 | 0.06237 |
| Hybrid · Release | Telescoping arm | 40 ms | 0.06816 | −0.13620 |

Direct wins the example on the rover while losing the [seven-body comparison](driving.md) in every training block. Hybrid with Hold leads Release on this one start. In the [larger follow-up](horizon.md), Release has the higher average. The viewer is useful for seeing how a controller moves. The paired study measures consistency.

## Inspect one decision

Pause and look at the chosen bar. The first command is zero. In every comparison except Direct alone, bars 2–9 are the same four positive and negative directions available to Rank. The remaining bars are the model’s own proposals. Hover over each bar to see its source. All scores are relative ranks. The **base forecast** is the model’s estimate of the next reward.

Use the command inspection table to see how each command would have done if held for two intervals. These are isolated simulator copies made on request. The controller receives only the result of its issued command and normally replans after one interval. The table cannot tell which command would lead to the best 20-second run.

The view runs inference with the downloaded numerical weights. It requires the local viewer service. From the repository root, run `.venv/bin/python -m lab.watch --live-3d --no-browser --port 8770`. The [study](README.md) compares all twelve fits. See [reproduction](reproduce.md) for a replay of both sides against the archived measurements.
