# Generated flight after an unexpected motor reversal

Does a policy that survived takeoff retain or regain a stable hold after one anonymous motor wire reverses? Use this paired development screen on frozen Loop checkpoints. The result is specific to generated ColdLesson launches, the checkpoint, the switch time and the follow-up window. Reserve native flight and independent training replications for separate evaluation.

## Run and replay

From the repository root, use a Python environment with the training dependencies and a fresh output path.

```bash
python -m lab.continual.loop.change_flight panel.npz \
  --weight a=first.npz --weight b=second.npz \
  --seed 6015300 --batch 32 --seconds 8 --at 75 --channels 12 38 --pair
python -m lab.continual.loop.change_flight panel.npz
python -m lab.continual.loop.change_flight panel.npz \
  --weight a=first.npz --weight b=second.npz --replay
```

Bare paths after the output use their filename stems as labels. Use distinct names for checkpoints with the same stem. The defaults are 12 sensors, steady and single branches, one CPU thread and one checkpoint at a time. Larger packs require equally shaped checkpoints. Replay reads the recorded settings and checks the ordered model names, SHA-256 digests, protocol, PyTorch version, ports, delays and all recorded ticks for exact equality. Keep the original checkpoints. The compressed archive contains their digests and no weights. Summarizing an existing archive needs only the analysis dependencies.

## Pairing

Each batch uses one seed with the same draw as `cold_scan._make`. Batch size and total duration affect the draws. The 12- and 38-sensor versions share physical starts. NumPy's separate seeded generator ranks four uniform draws per launch to sample two distinct ports in order. All models and sensor widths use those same ports. A single reversal changes the first port. The optional double reverses both at once.

Run the prefix once per controller. Fork the full world, rotor speeds, pending commands, controller state, previous observations and feedback at zero-based packet `at`. Each command spans 40 ms. The default switch is at 3 s of an 8 s life. Leave at least 1 s before and 2 s after. Branches share the same exploration draws. Only new commands entering the simulator are negated from the switch onward. A 40 ms queue retains the last sent command during the first changed interval. The controller remembers its own issued actions and receives no change label.

## Reading the results

The JSON lines report all launches together and separately by delivery delay (0 or 40 ms). For each model and width, both branches exclude any launch with contact before the switch. `launches` and `survived` give denominators. Different controllers may have different survivors.

- `contact` counts lives with contact in the remaining time. `first_s` is mean time from change through the first contact tick, capped at the follow-up length. `stable_s` counts stable seconds before that contact, averaged over survivors. Each 20 ms endpoint must have position error <0.4 m, vertical error ≤0.2 m, speed ≤0.5 m/s and tilt ≤15°.
- A hold is 50 consecutive stable ticks. `late_hold` requires a hold beginning at least one second after change and `final_hold` checks the final second. `regained` requires at least one unstable tick after change followed by a hold on the original flight. To isolate actual loss and recovery among previously stable flights, use `prior_hold` (last full second before change), `prior_lost` (any subsequent loss including contact), and `prior_regained` (held again before contact).
- `relaunched` counts lives with a release from downtime. `relaunch_hold` counts lives achieving a full hold after any relaunch, excluding the release tick. `regain_s` and `relaunch_hold_s` average seconds from change to the first qualifying hold's completion among successes only. Empty means are null. Short windows censor recovery.
- `added` and `avoided` count discordant contact pairs against steady. `gained_hold` and `lost_hold` compare late holds. Mean differences use changed minus steady. Single and double use the same steady comparison.
- `trace` axes are model, channel count, branch, launch and 20 ms tick. Codes are 0 outside, 1 stable, 2 down including the contact tick, 3 release. Validation checks matching histories, delayed first intervals, deterministic ports and one-second downtime. `lag` is a boolean per launch and `ports` gives the two candidate wire indices.
