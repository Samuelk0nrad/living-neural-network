# Would later readings change the result?

[Diagnostic design](practice-length-design.md) · [Original visits](practice-length.md) · [Longer training](exposure.md)

Both versions use their own learned requests for 2.56 seconds. Then Always takes every midpoint and Once suppresses them all. Requested continues the original policy. Idle sends zero from the start. We measure the final ten seconds of a 20-second visit, before call costs. Each difference and win count compares that schedule to Requested.

| Worlds | Training | Idle | Requested | Always | Change | Wins | Once | Change | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All worlds | Longer | -0.72375 | 0.42610 | 0.42531 | -0.00079 | 4/8 | 0.42159 | -0.00451 | 2/8 |
| All worlds | Wider + longer | -0.72375 | 0.38490 | 0.30107 | -0.08383 | 0/8 | 0.40273 | 0.01783 | 6/8 |
| No continuous drift | Longer | -0.70129 | 0.51956 | 0.51870 | -0.00087 | 3/8 | 0.51821 | -0.00135 | 2/8 |
| No continuous drift | Wider + longer | -0.70129 | 0.47320 | 0.38188 | -0.09133 | 0/8 | 0.49312 | 0.01991 | 6/8 |
| Stabilization | Longer | -0.83122 | 0.12293 | 0.12919 | 0.00626 | 3/8 | 0.11274 | -0.01018 | 2/8 |
| Stabilization | Wider + longer | -0.83122 | 0.03314 | -0.03847 | -0.07161 | 0/8 | 0.04038 | 0.00724 | 4/8 |

The first six paired visits motivated this diagnostic. The intervention changes the evidence, amount of computation, feedback timing and options to revise a command together. A gain under Always indicates that the full package helps in those worlds. It does not show which individual readings were worth buying. A passive body often starts near the target in stabilization worlds. The idle control measures how hard it is to stay there without sending commands.
