# Does local control last a minute?

[Twenty-second results](native-results.md) · [Frozen simulator protocol](../../lab/continual/loop/minute_flight.py) · [Training with old visits](trajectory-replay.md)

## Choice before measuring

The original 20-second checks use 32 starts with each delay. The alternating model cleared many flights but frequently violated at least one hover limit. The question is whether it can stay in a small region over a longer interval, especially when practice on other bodies has recovered part of its arm performance.

Test all four frozen checkpoints below. The third and fourth are the matched comparison for choosing earlier visits by return. The other two give context and have different training budgets. All descend from one parent fit. No checkpoint is replaced after inspecting the flights.

| Checkpoint | SHA-256 |
|---|---|
| follow-mixed-a-practice | `dc7fa5f7b1058656e67a7ae01a4a013307cee5970c52d5825878371b81162651` |
| return-many-a-plain | `e59fcbde7008507dabdab1d4316b404a9ff500a0ce0c42a5499037e26ad583c6` |
| replay-main-a-plain | `146e24c6b38047a95299f7bcdeb86395092fa71ac0f4f203a02d3c451f328f09` |
| replay-main-a-better | `441fdc06ac537f039d84181bf27d7f274eb2cca71d516d358516e376b1ecc884` |

## Measurement

Each student starts cold, controls its own motors at 25 Hz and sees the target fixed at launch. Evaluate both 12 and 38 sensors, each with zero or one packet of delay. Reuse 64 public launch seeds from 3187000 through 3187063 with paired wiring. That yields 256 visits per checkpoint. The four settings on a given seed are related observations. Each visit lasts 60 simulated seconds.

The primary measure is seconds stable **after the first second and before first contact**, capped at 59. Report it for each sensor count and delay. Secondary measures include clearance and strict holds at 5, 20 and 60 seconds. A strict hold requires staying inside all four limits at every eligible tick. Read position, vertical error, speed and tilt at 50 Hz using the original simulator's thresholds. Check the first deviation after stability, first return to the limits and peak distance before contact. Re-entry on one tick need not mean a sustained recovery. Only reward includes later launches.

This is a test of selected development models on fresh simulated launches. The sample of starts gives no estimate of between-training variability or real-world performance. The locked demonstration and the blind evaluation are separate.

Run the following command at the repository root with one numerical thread per process. Interrupted panels resume on matching code and weights. Add `--verify` to validate the completed archive and the checkpoint hashes without flying again.

```bash
python -m lab.continual.loop.minute_flight /tmp/round12-minute --weight follow-mixed-a-practice=research/round-12/local-study/students/follow-mixed-a-practice.npz --weight return-many-a-plain=research/round-12/local-study/students/return-many-a-plain.npz --weight replay-main-a-plain=research/round-12/local-study/students/replay-main-a-plain.npz --weight replay-main-a-better=research/round-12/local-study/students/replay-main-a-better.npz --jobs 2
```
