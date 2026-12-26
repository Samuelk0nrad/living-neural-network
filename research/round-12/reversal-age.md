# When in a flight can the model recover?

[Training and shorter reversal tests](course-results.md) · [Which part of history helps?](history-switch.md)

With one motor reversed at three seconds, **122 of 256** flights trained on reversals held steady throughout the last second of a five-second recovery window. The matched controller trained on unchanged wiring did so **zero** times. On the controller trained on reversals, 185 stayed clear of contact, and 114 of 193 prior holders that lost their hold regained it for at least one full second. These are three different outcomes. A flight can regain and then crash.

A single surprise one second into flight proved harder. Only 61 of 256 ended in a hold. After six seconds of experience, 136 did. The later switches also start from a more settled body and select different survivors. This experiment cannot attribute the difference specifically to memory. Simultaneous changes to two motors still broke most flights. At three seconds, only 9 of 256 ended in a hold.

## Protocol

One training run per condition. Three independent replays of the same 256 generated 12-reading launches use the same disturbances, ports and delays. The identical unchanged trajectories were checked across files. The simulator reverses future motor commands without telling the network. The one-packet delay group keeps commands already in the queue. Weights stay fixed. These public probes do not qualify a new controller.

Each cell shows **clear · final hold · regained/lost** five seconds after the indicated switch. Clear and final hold use all starts. Clear requires no contact since launch. Final hold also requires stability throughout the last second. Prior counts first flights stable throughout the preceding second. Regained counts those that lost that hold and recovered for a full second before first contact. A dash means no prior holders lost stability.

| Controller | Switch (s) | Lag (ms) | Starts | Prior | Steady | Single | Double |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| copy-flip-a-plain | 1 | all | 256 | 81 | 248 · 222 · 14/18 | 128 · 61 · 31/80 | 12 · 1 · 3/81 |
| copy-flip-a-plain | 1 | 0 | 135 | 48 | 132 · 123 · 5/6 | 82 · 48 · 24/47 | 9 · 1 · 2/48 |
| copy-flip-a-plain | 1 | 40 | 121 | 33 | 116 · 99 · 9/12 | 46 · 13 · 7/33 | 3 · 0 · 1/33 |
| copy-flip-a-plain | 3 | all | 256 | 197 | 246 · 226 · 12/18 | 185 · 122 · 114/193 | 37 · 9 · 10/197 |
| copy-flip-a-plain | 3 | 0 | 135 | 114 | 132 · 123 · 6/9 | 107 · 74 · 68/110 | 26 · 7 · 8/114 |
| copy-flip-a-plain | 3 | 40 | 121 | 83 | 114 · 103 · 6/9 | 78 · 48 · 46/83 | 11 · 2 · 2/83 |
| copy-flip-a-plain | 6 | all | 256 | 222 | 245 · 225 · 2/11 | 204 · 136 · 125/202 | 56 · 16 · 19/222 |
| copy-flip-a-plain | 6 | 0 | 135 | 123 | 132 · 121 · 1/7 | 113 · 80 · 67/103 | 42 · 14 · 15/123 |
| copy-flip-a-plain | 6 | 40 | 121 | 99 | 113 · 104 · 1/4 | 91 · 56 · 58/99 | 14 · 2 · 4/99 |
| copy-steady-a-plain | 1 | all | 256 | 86 | 250 · 218 · 39/42 | 7 · 1 · 1/86 | 0 · 0 · 0/86 |
| copy-steady-a-plain | 1 | 0 | 135 | 50 | 131 · 122 · 14/15 | 6 · 1 · 1/50 | 0 · 0 · 0/50 |
| copy-steady-a-plain | 1 | 40 | 121 | 36 | 119 · 96 · 25/27 | 1 · 0 · 0/36 | 0 · 0 · 0/36 |
| copy-steady-a-plain | 3 | all | 256 | 152 | 249 · 224 · 26/27 | 2 · 0 · 0/152 | 0 · 0 · 0/152 |
| copy-steady-a-plain | 3 | 0 | 135 | 95 | 130 · 123 · 8/8 | 1 · 0 · 0/95 | 0 · 0 · 0/95 |
| copy-steady-a-plain | 3 | 40 | 121 | 57 | 119 · 101 · 18/19 | 1 · 0 · 0/57 | 0 · 0 · 0/57 |
| copy-steady-a-plain | 6 | all | 256 | 218 | 249 · 221 · 24/33 | 2 · 1 · 1/218 | 0 · 0 · 0/218 |
| copy-steady-a-plain | 6 | 0 | 135 | 122 | 130 · 123 · 3/6 | 2 · 1 · 1/122 | 0 · 0 · 0/122 |
| copy-steady-a-plain | 6 | 40 | 121 | 96 | 119 · 98 · 21/27 | 0 · 0 · 0/96 | 0 · 0 · 0/96 |

## Reproduction

Run the following from the repository root in the training environment. The first command only needs NumPy and the saved evidence. The loop checks each trajectory against the saved weights on CPU.

```sh
python -m lab.continual.loop.reversal_age
d=research/round-12/local-study
for packet in 25 75 150
do
  python -m lab.continual.loop.change_flight "$d/changes/age-$packet.npz" \
    "$d/students/copy-flip-a-plain.npz" "$d/students/copy-steady-a-plain.npz" \
    --seed 2637000 --batch 256 --seconds 11 --at "$packet" --pair --pack 2 --replay
done
```
