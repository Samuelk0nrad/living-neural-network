# What will I see with the two live files?

These tables compare the exact 80 ms and 100 ms model files from
[the viewer](../round-5/live.md) over 96 fresh starts. The [plan](checkpoints-protocol.md)
was committed at `1bf150e`. We fixed each checkpoint before measuring
these results. Each body gets the same 96 seeds. The seven-body average
excludes the tray, crane and tanks.

Across the seven bodies the ordinary comparison was inconclusive.
The 80 ms model improved the cart and tracker but gave up more
on the rover than it gained on those tasks combined. With extra
delay it had a clear average advantage. It had fewer crashes
and falls in all three categories under both conditions.

This diagnostic estimates uncertainty from the starting conditions
for **one pair of trained files**. The [training comparison](control.md)
uses 12 separate fits. Its intervals include variation between fits.
Here we use 20,000 resamples of the 96 complete starts. Each start
keeps all bodies together. Wins count paired visits with higher reward.
Scores cover 20 seconds except for the tank result after the swap.

[Raw visits](./data/checkpoint-trials.json) · [Evaluation](../../lab/continual/checkpoint_trials.py) ·
[Analysis](../../lab/continual/checkpoint_results.py)

## Ordinary motors

[Watch the first tank visit](http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=immediate&seed=58000&stop=1)

| Measure | New 80 ms | Previous 100 ms | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | -0.0089 | -0.0001 | -0.0087 | [-0.0243, +0.0068] | 384/672 |
| Telescoping arm | +0.4164 | +0.3783 | +0.0380 | [-0.0129, +0.0881] | 56/96 |
| Reaching arm | +0.0295 | +0.0538 | -0.0243 | [-0.0727, +0.0220] | 54/96 |
| Planar drone | -0.8671 | -0.8730 | +0.0060 | [+0.0012, +0.0108] | 58/96 |
| Cart and pole | -0.0777 | -0.1801 | +0.1024 | [+0.0574, +0.1470] | 68/96 |
| Tracker | +0.6493 | +0.6276 | +0.0218 | [+0.0056, +0.0377] | 61/96 |
| Quadcopter | -0.5062 | -0.5165 | +0.0103 | [-0.0042, +0.0245] | 55/96 |
| Rover | +0.2938 | +0.5090 | -0.2152 | [-0.2994, -0.1322] | 32/96 |
| Tilting tray | -0.7967 | -0.8670 | +0.0703 | [+0.0517, +0.0893] | 77/96 |
| Overhead crane | -0.8290 | -0.7863 | -0.0428 | [-0.1035, +0.0164] | 54/96 |
| Connected tanks | +0.6483 | +0.6802 | -0.0319 | [-0.0538, -0.0123] | 43/96 |
| Tanks after target swap | +0.5870 | +0.5726 | +0.0144 | [-0.0048, +0.0337] | 57/96 |

| Event | New 80 ms | Previous 100 ms | Change |
| --- | ---: | ---: | ---: |
| Planar crashes | 1188 | 1217 | -29 |
| Cart falls | 1004 | 1105 | -101 |
| Quad crashes | 963 | 990 | -27 |

## 40 ms of additional motor delay

[Watch the first tank visit](http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=immediate&seed=58000&stop=1&delay=40)

| Measure | New 80 ms | Previous 100 ms | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | -0.1639 | -0.2345 | +0.0706 | [+0.0528, +0.0878] | 432/672 |
| Telescoping arm | -0.2647 | -0.4873 | +0.2227 | [+0.1601, +0.2851] | 77/96 |
| Reaching arm | -0.0309 | -0.0510 | +0.0201 | [-0.0311, +0.0686] | 64/96 |
| Planar drone | -0.8642 | -0.8667 | +0.0025 | [-0.0031, +0.0079] | 51/96 |
| Cart and pole | -0.2284 | -0.2608 | +0.0324 | [+0.0083, +0.0572] | 57/96 |
| Tracker | +0.4892 | +0.1743 | +0.3149 | [+0.2882, +0.3419] | 95/96 |
| Quadcopter | -0.5184 | -0.5255 | +0.0071 | [-0.0047, +0.0188] | 51/96 |
| Rover | +0.2700 | +0.3753 | -0.1053 | [-0.1798, -0.0318] | 37/96 |
| Tilting tray | -0.8631 | -0.9138 | +0.0507 | [+0.0355, +0.0664] | 77/96 |
| Overhead crane | -0.6664 | -0.6284 | -0.0380 | [-0.0986, +0.0229] | 47/96 |
| Connected tanks | +0.6115 | +0.6128 | -0.0013 | [-0.0240, +0.0198] | 49/96 |
| Tanks after target swap | +0.5435 | +0.5005 | +0.0430 | [+0.0155, +0.0705] | 59/96 |

| Event | New 80 ms | Previous 100 ms | Change |
| --- | ---: | ---: | ---: |
| Planar crashes | 1178 | 1182 | -4 |
| Cart falls | 1151 | 1184 | -33 |
| Quad crashes | 990 | 1012 | -22 |
