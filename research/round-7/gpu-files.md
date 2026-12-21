# Which GPU file held up on the same starts?

**Nominate Large original, Adaptive 8/16, fit 341 for a separate test.**
The leading GPU file (Large original, Adaptive 8/16, fit 341) changed ordinary reward by +0.00249
and reward with 40 ms motor delay by +0.08762 against Adaptive 341.
The [rule](gpu-files-protocol.md) was locked at `ce54533` before these
starts. Choosing the leader on these data can overstate its advantage.

## Results for all eight controllers

Each [shortlisted file](gpu-shortlist.md) and both controls saw starts
94000–94015 on seven equally weighted bodies at each timing. Across
1,792 visits of 20 seconds each, the controllers made 448,000 decisions
and considered 8,960,000 proposals. Only the six GPU files compete.

Rank by the smaller gain over Adaptive 341. Exact ties favor fewer types
of increased ordinary failures against fixed 460, higher combined reward,
fewer parameters, lower training seed and then case key. Calculations use
full precision. Failures count planar crashes, cart falls and quad crashes
over 16 starts each. Automatic restarts can produce multiple incidents.

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16, fit 341 | +0.06765 | -0.11851 | +0.00000 | 200 / 159 / 160 | 196 / 179 / 166 |
| Fixed 8, fit 460 | -0.01523 | -0.16038 | -0.08288 | 200 / 178 / 161 | 199 / 194 / 166 |
| Large original, Adaptive 8/16, fit 341 | +0.07015 | -0.03089 | +0.00249 | 199 / 153 / 166 | 203 / 181 / 171 |
| Largest original, Adaptive 8/16, fit 343 | +0.06933 | -0.05338 | +0.00168 | 196 / 167 / 165 | 200 / 198 / 168 |
| Small signed, Adaptive 8/16, fit 344 | +0.06649 | -0.05346 | -0.00117 | 201 / 162 / 167 | 190 / 186 / 170 |
| Small original, Adaptive 8/16, fit 345 | +0.06548 | -0.05876 | -0.00218 | 203 / 169 / 167 | 198 / 177 / 171 |
| Medium signed, Adaptive 8/16, fit 342 | +0.04775 | -0.02560 | -0.01990 | 202 / 180 / 163 | 192 / 192 / 167 |
| Small original, Fixed 8, fit 340 | +0.04630 | -0.05595 | -0.02135 | 203 / 154 / 161 | 196 / 168 / 167 |

## Leading file and failure costs

Fit 341, case `large-original/adaptive` with 277,818 weights.

SHA-256 `78a1bee8bad33a13e3d405206b605eceb85e353dc389fd590cb247bfeddc7834`

Relative to Adaptive 8/16, fit 341, the file had -1 planar crashes,
-6 cart falls and +6 quad crashes with ordinary motors.
The delayed changes were +7, +2 and +5.

Relative to Fixed 8, fit 460, the file had -1 planar crashes,
-25 cart falls and +5 quad crashes with ordinary motors.
The delayed changes were +4, -13 and +5.

| Body | Ordinary vs Adaptive 341 | 40 ms vs Adaptive 341 | Ordinary vs 460 | 40 ms vs 460 |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.05784 | +0.49651 | +0.21150 | +0.48807 |
| Reaching arm | -0.00075 | +0.03905 | +0.17873 | +0.11286 |
| Planar drone | +0.01165 | -0.00517 | +0.00639 | +0.00202 |
| Cart and pole | +0.02791 | -0.01120 | +0.15727 | +0.08905 |
| Tracker | +0.00243 | +0.04630 | +0.01326 | +0.10157 |
| Quadcopter | -0.01416 | -0.01109 | -0.01858 | -0.02996 |
| Rover | -0.06745 | +0.05891 | +0.04909 | +0.14280 |

The live default remains fixed 460. This screen does not decide which
[training recipe](scale.md) generalizes best. No additional mechanism
or hidden goal test entered either stage of the file ranking.

[Saved visits](./data/gpu-files.json) · [Evaluation](../../lab/continual/attention/gpu_files.py) ·
[Ranking](../../lab/continual/attention/gpu_files_choice.py)

Check with `.venv/bin/python -m lab.continual.attention.gpu_files_choice --check`.
