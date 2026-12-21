# Choosing one 80 ms checkpoint

**Fit 341** ranked first. We compared each file with fit 460
at both timings and ranked it by its weaker result.
This is a development result. All seven files use exactly the same
training and planning recipe. Each received the same 16 starts on
each of seven mechanisms. No later mechanisms were consulted.
The [rule](selection-protocol.md) was fixed at `9ac2d3a`.

| Fit | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| ---: | ---: | ---: | ---: | --- | --- |
| 340 | +0.04870 | -0.10624 | +0.02995 | 203 / 174 / 155 | 196 / 178 / 161 |
| 341 | +0.07679 | -0.06350 | +0.07033 | 199 / 153 / 158 | 200 / 181 / 164 |
| 342 | +0.06106 | -0.08736 | +0.04883 | 199 / 151 / 164 | 197 / 177 / 165 |
| 343 | +0.04736 | -0.11196 | +0.02423 | 198 / 158 / 166 | 199 / 192 / 168 |
| 344 | +0.04881 | -0.10421 | +0.03198 | 198 / 168 / 156 | 190 / 183 / 161 |
| 345 | +0.05667 | -0.12286 | +0.01333 | 198 / 168 / 165 | 194 / 177 / 170 |
| 460 | +0.00646 | -0.13619 | +0.00000 | 199 / 168 / 166 | 194 / 194 / 164 |

Failures list planar crashes, cart falls and quad crashes in that
order. The columns below are diagnostics, excluded from the ranking.

| Fit | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 340 | +0.8531 | +0.4103 | +0.7792 | +0.3089 | +0.4644 | +0.2128 |
| 341 | +0.8770 | +0.3874 | +0.7807 | +0.2911 | +0.4666 | +0.1990 |
| 342 | +0.8721 | +0.3926 | +0.7808 | +0.3121 | +0.3888 | +0.1233 |
| 343 | +0.8323 | +0.4233 | +0.7672 | +0.3078 | +0.4282 | +0.1658 |
| 344 | +0.8513 | +0.3982 | +0.7720 | +0.2841 | +0.3982 | +0.1265 |
| 345 | +0.8593 | +0.4131 | +0.7833 | +0.2796 | +0.3845 | +0.1366 |
| 460 | +0.8855 | +0.4419 | +0.8523 | +0.3193 | +0.4749 | +0.2103 |

[Selected weights](ends-4-341.npz) · [All development visits](./data/file-selection.json) ·
[Runner](../../lab/continual/file_trials.py) · [Decision](../../lab/continual/file_results.py)
