# Historical offset diagnostics

These rounded values were recorded during early development. They are retained for
context. The large raw recordings were temporary. The earlier probe ran on 8-bit
frames sampled every fifth tick, delayed selection until the middle of the
recording, used a different acceptance threshold and had no hard stop if an eye
was still closed. In that case the eye could keep fitting on the evaluation data.
It also used a different random weight draw. Those runs cannot establish the
accuracy of the final code. The current `probe_eye.py` stops fitting at halfway.
Use `measure_offsets.py` and `offsets.json` for the final paired comparison.

The entries show the fraction of target / first other offset error removed after
controlling for puck position. The formula uses its 21 outputs, while each eye
column uses its two peak coordinates unless indicated otherwise. The same
appearance was used to fit and score the decoder, on separate stretches.
“Random” in the record column describes the driver. “Blind” is the inner brain
with no camera input and “babble” adds smooth random movement to its commands.

| record | formula (`senses`, all 21 numbers) | eye, pretrained | eye, random weights | eye on the picture's own colours (`pixels`) |
|---|---|---|---|---|
| random, look seed 0 | 0.90 / 0.40 | **0.97** / 0.10 | 0.88 / 0.09 | 0.99 / 0.10 |
| random, look seed 1 | 0.09 / 0.75 | **0.90** / −0.17 | 0.40 / −0.13 | −0.12 / −0.31 |
| random, look seed 2 | −0.14 / 0.65 | **0.99** / 0.01 | 0.23 / 0.02 | 0.95 / 0.02 |
| random, twin seed 1 | 0.06 / 0.17 | **0.89** / −0.15 | −0.04 / −0.00 | 0.07 / −0.37 |
| random, twin seed 2 | −0.11 / 0.02 | **0.98** / 0.01 | −0.01 / −0.00 | 0.86 / 0.03 (all 7: 0.86 / **0.88**) |
| babble, look seed 0 | 0.91 / 0.12 | **0.97** / −0.07 | 0.79 / 0.00 | |
| babble, look seed 1 | 0.03 / 0.77 | **0.92** / −0.05 | 0.37 / −0.04 | |
| babble, look seed 2 | −0.15 / 0.64 | **0.95** / 0.01 | −0.07 / 0.00 | |
| babble, twin seed 2 | −0.28 / 0.22 | **0.97** / 0.01 | −0.00 / −0.00 | |
| blind, look seed 0 | | 0.95 / −0.09 | | |
| blind, look seed 1 | | never sure (0.00) | | |
| blind, look seed 2 | | −0.07 / 0.09 | | |

