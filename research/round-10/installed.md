# Round 10 · A direct test against the installed live controller

## Protocol recorded before scoring

22 December 2026. This is a diagnostic about **three fixed files**. The study selected the relative ranking method before this additional comparison. Each preset uses the file already installed in Live 3D. There is no training, tuning, file search or automatic change to the live default.

| Short name | Viewer preset | Training fit | Fixed weights |
| --- | --- | ---: | --- |
| Default | `candidate` | 460 | Scaled proposals |
| Original | `r10-original` | 1000 | Standard live reward correction |
| Ranking | `r10-relative-regret` | 1000 | Same Original predictor plus the learned command ranking rule |

Use all **96 paired starts, 190000 through 190095**, reserved for this comparison. Give each preset a fresh copy of the same body, wiring and random command menus. A visit lasts 20 seconds, with a new decision every 80 ms. Each model sees only its own observations and feedback. The planner uses the usual squared-radius proposals, alternating between 19 and 21 options for 250 decisions and 5,000 proposals. Run each of the eleven bodies without added delay and again with a 40 ms motor delay.

The main outcome is mean reward over the seven established bodies, weighted equally within each start and reported separately for each timing. They are the telescoping arm, reaching arm, planar drone, cart and pole, tracker, quadcopter and rover. Report the tray, crane, tanks and wheel separately as a transfer group. Also report the eleven-body average, every individual body and the tanks after their target swap. Count every crash or fall on the planar drone, cart and pole, and quadcopter, including repeated events after a reset.

Use the [fixed-file goal tests](../../lab/continual/file_trials.py) at ordinary timing. Score the final ten seconds of center, ring and reversed goals across four generated physics families, plus the moving goal. The goal reverses after ten seconds. These generated visits feed back the final reading of each command, while scores average all 20 ms ticks in the final ten seconds. The ring and moving tests also compare matched feedback with feedback for a center goal. Keep these tests separate from the eleven bodies.

Report **Ranking minus Default**, **Original minus Default** and **Ranking minus Original**. The last contrast isolates the ranking rule on one shared predictor. The other contrasts include different training runs and network designs. Positive reward changes favor the first file. More failures count against it. Count paired wins on whole starts before rounding, keeping ties separate. Report percentile 95% intervals from 20,000 paired bootstrap resamples of the 96 start IDs, using NumPy seed 190101 and the same resamples for every contrast. Keep all bodies and conditions from a start together. The intervals are descriptive, with no adjustment for multiple outcomes.

The unit is **one simulator start**. The results can describe these exact files on new starts. They cannot establish how reliably the training procedure produces a stronger model, or whether the behavior transfers to real hardware. That requires independent training runs or physical tests.

Verify the registered file hashes, equal proposal streams and complete paired records. Cross-check all three presets against the actual in-memory viewer at both timings, including issued commands, reward summaries and failures. The [live guide](live.md) explains the controls and the distinction between rank and reward.

## Measurements on the reserved starts

**Ranking scored higher than Default on the seven main bodies.** It won 79 of 96 paired starts at ordinary timing (+0.07134 mean reward) and 91 of 96 with 40 ms delay (+0.15704). The telescoping arm accounts for over half of each average gain.

**How much did the learned rule contribute?** Original already gained +0.06647 and +0.13965 over Default. On that same predictor, adding Ranking changed ordinary reward by +0.00487, with an interval spanning zero. The change was clearer with motor delay (+0.01739) and after a goal reversal (+0.06181). Those two intervals stayed above zero.

**Transfer still depends on timing.** Compared with Default, Ranking gained +0.04062 on the four transfer bodies at ordinary timing but lost ground with delay (-0.02171), particularly on the crane and reaction wheel. The delayed cart and pole recorded 112 fewer falls. All three models still crashed or fell repeatedly on the planar drone, cart and pole, and quadcopter.

The three fixed presets completed all **10,368 visits**. These include 6,336 ordinary and delayed body visits and 4,032 generated goal visits. The controllers made 2,592,000 decisions in total. The default stays on fit 460.

**Reading the tables.** The first table in each section shows raw scores. Each change gives the difference in mean reward, its paired 95% interval and **wins / ties** out of 96 starts for the first file. A win means higher reward on that start. The failure tables use total events across 96 visits per body instead. There, a win means fewer events and a negative change is better. Interval endpoints can be fractional after interpolation. A feedback benefit measures how much the appropriate feedback improved that goal's score over center feedback.

### Whole visits

| Measure | Default | Original | Ranking |
| --- | ---: | ---: | ---: |
| Seven-body mean | 0.00090 | 0.06737 | 0.07224 |
| Seven bodies with 40 ms delay | -0.15172 | -0.01207 | 0.00532 |
| Four transfer bodies | -0.38427 | -0.35811 | -0.34365 |
| Four transfer bodies, 40 ms delay | -0.35733 | -0.38493 | -0.37904 |
| All eleven bodies | -0.13916 | -0.08735 | -0.07899 |
| All eleven bodies, 40 ms delay | -0.22649 | -0.14765 | -0.13444 |

| Paired change | Ranking − Default | Original − Default | Ranking − Original |
| --- | ---: | ---: | ---: |
| Seven-body mean | +0.07134 [+0.05675, +0.08632] · 79/0 | +0.06647 [+0.05067, +0.08259] · 76/0 | +0.00487 [-0.00205, +0.01176] · 57/0 |
| Seven bodies with 40 ms delay | +0.15704 [+0.14143, +0.17267] · 91/0 | +0.13965 [+0.12411, +0.15517] · 93/0 | +0.01739 [+0.00909, +0.02613] · 63/0 |
| Four transfer bodies | +0.04062 [+0.02215, +0.05947] · 64/0 | +0.02616 [+0.00705, +0.04607] · 52/0 | +0.01445 [+0.00376, +0.02526] · 58/0 |
| Four transfer bodies, 40 ms delay | -0.02171 [-0.04047, -0.00277] · 34/0 | -0.02760 [-0.04472, -0.01032] · 34/0 | +0.00589 [-0.00076, +0.01293] · 54/0 |
| All eleven bodies | +0.06017 [+0.04921, +0.07096] · 82/0 | +0.05182 [+0.03966, +0.06415] · 75/0 | +0.00835 [+0.00271, +0.01380] · 63/0 |
| All eleven bodies, 40 ms delay | +0.09204 [+0.07960, +0.10444] · 90/0 | +0.07884 [+0.06720, +0.09044] · 88/0 | +0.01321 [+0.00725, +0.01942] · 64/0 |

### By body, ordinary timing

| Measure | Default | Original | Ranking |
| --- | ---: | ---: | ---: |
| Telescoping arm | 0.38503 | 0.67966 | 0.67775 |
| Reaching arm | -0.00192 | 0.11879 | 0.10350 |
| Planar drone | -0.88780 | -0.88414 | -0.88525 |
| Cart and pole | -0.04556 | -0.08292 | -0.05331 |
| Tracker | 0.64036 | 0.66725 | 0.66929 |
| Quadcopter | -0.50531 | -0.52951 | -0.51876 |
| Rover | 0.42150 | 0.50249 | 0.51247 |
| Tilting tray | -0.79327 | -0.76456 | -0.76135 |
| Overhead crane | -0.83688 | -0.77254 | -0.78290 |
| Connected tanks | 0.65906 | 0.68177 | 0.68268 |
| Reaction wheel | -0.56598 | -0.57709 | -0.51304 |
| Tanks after target swap | 0.57364 | 0.57296 | 0.57470 |

| Paired change | Ranking − Default | Original − Default | Ranking − Original |
| --- | ---: | ---: | ---: |
| Telescoping arm | +0.29271 [+0.23851, +0.35372] · 96/0 | +0.29462 [+0.24051, +0.35604] · 96/0 | -0.00191 [-0.00668, +0.00263] · 21/57 |
| Reaching arm | +0.10542 [+0.07441, +0.13743] · 77/0 | +0.12072 [+0.08604, +0.15703] · 76/0 | -0.01530 [-0.04556, +0.01433] · 47/0 |
| Planar drone | +0.00255 [-0.00192, +0.00687] · 58/0 | +0.00366 [-0.00015, +0.00735] · 59/0 | -0.00111 [-0.00514, +0.00291] · 47/0 |
| Cart and pole | -0.00775 [-0.06756, +0.04893] · 54/0 | -0.03736 [-0.09523, +0.01914] · 46/0 | +0.02961 [-0.00837, +0.06951] · 46/0 |
| Tracker | +0.02893 [+0.01730, +0.04119] · 71/0 | +0.02689 [+0.01449, +0.03981] · 67/0 | +0.00204 [-0.00287, +0.00726] · 26/40 |
| Quadcopter | -0.01345 [-0.02510, -0.00175] · 41/0 | -0.02420 [-0.03703, -0.01159] · 35/0 | +0.01075 [-0.00307, +0.02465] · 53/0 |
| Rover | +0.09097 [+0.02816, +0.15765] · 56/0 | +0.08099 [+0.01739, +0.14673] · 53/0 | +0.00997 [-0.01501, +0.03573] · 39/13 |
| Tilting tray | +0.03192 [+0.01378, +0.05067] · 65/0 | +0.02871 [+0.01001, +0.04762] · 64/0 | +0.00321 [-0.00549, +0.01318] · 33/38 |
| Overhead crane | +0.05398 [+0.00673, +0.10318] · 44/0 | +0.06434 [+0.01640, +0.11390] · 46/0 | -0.01036 [-0.02865, +0.00883] · 40/3 |
| Connected tanks | +0.02362 [+0.00937, +0.03846] · 55/0 | +0.02271 [+0.00886, +0.03719] · 57/0 | +0.00091 [-0.00528, +0.00705] · 46/16 |
| Reaction wheel | +0.05294 [+0.00245, +0.10402] · 50/0 | -0.01111 [-0.06016, +0.03995] · 38/0 | +0.06405 [+0.02444, +0.10334] · 65/0 |
| Tanks after target swap | +0.00106 [-0.01715, +0.01947] · 47/0 | -0.00068 [-0.01769, +0.01641] · 48/0 | +0.00174 [-0.01103, +0.01452] · 46/16 |

### By body, 40 ms delay

| Measure | Default | Original | Ranking |
| --- | ---: | ---: | ---: |
| Telescoping arm | -0.19915 | 0.43345 | 0.43656 |
| Reaching arm | -0.08228 | 0.04444 | 0.07795 |
| Planar drone | -0.87928 | -0.88189 | -0.88255 |
| Cart and pole | -0.23014 | -0.16252 | -0.11621 |
| Tracker | 0.47805 | 0.61276 | 0.60915 |
| Quadcopter | -0.52611 | -0.53923 | -0.51857 |
| Rover | 0.37688 | 0.40853 | 0.43093 |
| Tilting tray | -0.84350 | -0.84753 | -0.85071 |
| Overhead crane | -0.67226 | -0.76241 | -0.74498 |
| Connected tanks | 0.63885 | 0.66865 | 0.67312 |
| Reaction wheel | -0.55241 | -0.59842 | -0.59358 |
| Tanks after target swap | 0.56399 | 0.56365 | 0.57218 |

| Paired change | Ranking − Default | Original − Default | Ranking − Original |
| --- | ---: | ---: | ---: |
| Telescoping arm | +0.63571 [+0.56939, +0.70207] · 95/0 | +0.63260 [+0.56426, +0.70083] · 96/0 | +0.00311 [-0.01290, +0.01935] · 25/50 |
| Reaching arm | +0.16023 [+0.12574, +0.19611] · 84/0 | +0.12671 [+0.09120, +0.16314] · 75/0 | +0.03352 [+0.00683, +0.06093] · 58/0 |
| Planar drone | -0.00327 [-0.00786, +0.00133] · 53/0 | -0.00261 [-0.00732, +0.00186] · 45/0 | -0.00066 [-0.00449, +0.00325] · 50/0 |
| Cart and pole | +0.11394 [+0.08193, +0.14606] · 70/0 | +0.06763 [+0.03642, +0.09855] · 64/0 | +0.04631 [+0.01827, +0.07441] · 61/0 |
| Tracker | +0.13111 [+0.11685, +0.14571] · 95/0 | +0.13471 [+0.11966, +0.15012] · 92/0 | -0.00360 [-0.01043, +0.00292] · 40/8 |
| Quadcopter | +0.00754 [-0.00512, +0.01992] · 52/0 | -0.01311 [-0.02502, -0.00108] · 36/0 | +0.02065 [+0.01011, +0.03134] · 60/0 |
| Rover | +0.05406 [-0.01278, +0.12203] · 52/0 | +0.03165 [-0.03964, +0.10212] · 52/0 | +0.02240 [-0.01874, +0.06602] · 43/16 |
| Tilting tray | -0.00721 [-0.02400, +0.00934] · 47/0 | -0.00403 [-0.02115, +0.01281] · 46/0 | -0.00318 [-0.00849, +0.00189] · 41/17 |
| Overhead crane | -0.07272 [-0.14006, -0.00469] · 35/0 | -0.09015 [-0.15314, -0.02763] · 36/0 | +0.01743 [-0.00289, +0.04104] · 45/8 |
| Connected tanks | +0.03426 [+0.02053, +0.04852] · 64/0 | +0.02980 [+0.01602, +0.04379] · 64/0 | +0.00447 [-0.00152, +0.01052] · 42/18 |
| Reaction wheel | -0.04116 [-0.06907, -0.01333] · 35/0 | -0.04600 [-0.07195, -0.01972] · 31/0 | +0.00484 [-0.00999, +0.02043] · 50/0 |
| Tanks after target swap | +0.00818 [-0.01315, +0.02938] · 54/0 | -0.00035 [-0.02149, +0.02021] · 52/0 | +0.00853 [-0.00323, +0.02039] · 42/18 |

### Crashes and falls

| Measure | Default | Original | Ranking |
| --- | ---: | ---: | ---: |
| Planar drone | 1205 | 1194 | 1201 |
| Cart and pole | 981 | 1005 | 982 |
| Quadcopter | 966 | 1005 | 967 |
| Planar drone, 40 ms delay | 1174 | 1207 | 1174 |
| Cart and pole, 40 ms delay | 1150 | 1085 | 1038 |
| Quadcopter, 40 ms delay | 996 | 1026 | 990 |

| Paired change | Ranking − Default | Original − Default | Ranking − Original |
| --- | ---: | ---: | ---: |
| Planar drone | -4 [-22.025, +15] · 28/39 | -11 [-31, +9] · 38/30 | +7 [-11, +25] · 24/44 |
| Cart and pole | +1 [-54, +59] · 46/12 | +24 [-30, +80] · 41/10 | -23 [-62, +15] · 33/28 |
| Quadcopter | +1 [-14, +16] · 24/46 | +39 [+24, +53] · 11/38 | -38 [-55, -21] · 45/38 |
| Planar drone, 40 ms delay | +0 [-18, +18] · 30/37 | +33 [+17, +50] · 13/46 | -33 [-51, -15] · 41/39 |
| Cart and pole, 40 ms delay | -112 [-143, -80] · 60/20 | -65 [-94, -36] · 56/17 | -47 [-75, -19] · 48/27 |
| Quadcopter, 40 ms delay | -6 [-23, +12] · 33/36 | +30 [+17, +43] · 12/43 | -36 [-49, -23] · 39/50 |

### Goals in the final ten seconds

| Measure | Default | Original | Ranking |
| --- | ---: | ---: | ---: |
| Center | 0.81480 | 0.87521 | 0.87947 |
| Ring | 0.44934 | 0.60305 | 0.65561 |
| Ring feedback benefit | 0.77881 | 1.00354 | 1.06196 |
| After reversal | 0.32413 | 0.47101 | 0.53281 |
| Moving goal | 0.40212 | 0.41372 | 0.45852 |
| Moving feedback benefit | 0.14495 | 0.14042 | 0.18445 |

| Paired change | Ranking − Default | Original − Default | Ranking − Original |
| --- | ---: | ---: | ---: |
| Center | +0.06468 [+0.04544, +0.08746] · 79/0 | +0.06041 [+0.04132, +0.08233] · 81/0 | +0.00427 [-0.00364, +0.01218] · 34/28 |
| Ring | +0.20627 [+0.18682, +0.22511] · 95/0 | +0.15371 [+0.13203, +0.17429] · 92/0 | +0.05256 [+0.03670, +0.06893] · 69/0 |
| Ring feedback benefit | +0.28315 [+0.25589, +0.31096] · 95/0 | +0.22473 [+0.19745, +0.25344] · 95/0 | +0.05841 [+0.03988, +0.07733] · 69/0 |
| After reversal | +0.20868 [+0.18586, +0.23112] · 93/0 | +0.14688 [+0.12179, +0.17214] · 85/0 | +0.06181 [+0.04232, +0.08170] · 70/0 |
| Moving goal | +0.05640 [+0.02684, +0.08899] · 63/0 | +0.01159 [-0.02157, +0.04638] · 50/0 | +0.04480 [+0.01917, +0.07109] · 60/0 |
| Moving feedback benefit | +0.03950 [+0.00713, +0.07682] · 54/0 | -0.00453 [-0.04106, +0.03463] · 50/0 | +0.04403 [+0.01690, +0.07150] · 60/0 |

## Replay and verify

The [runner](../../lab/continual/trust/installed.py) loads frozen presets directly through the viewer registry. It records SHA-256 digests of the exact proposal menus and issued commands, in visit order as little-endian 64-bit floats. A separate check rebuilt the 19- and 21-option menus from the random draws by multiplying each command by its largest absolute motor value. All 10,368 menu streams matched, including both timings on the eleven bodies.

Six in-memory Live 3D comparisons cover every contrast at both timings. Across 3,000 controller decisions the inspector's highest score selected the issued command. The proposal and command digests, early, full and late rewards, and failure counts matched the independent rollouts exactly. To replay those comparisons with a local viewer, open any link below.

- [Rover · Ranking vs Default · 190000](http://127.0.0.1:8770/live.html?body=rover&model=r10-relative-regret&reference=candidate&seed=190000&delay=0&stop=1)
- [Reaching arm, 40 ms delay · Original vs Default · 190000](http://127.0.0.1:8770/live.html?body=arm&model=r10-original&reference=candidate&seed=190000&delay=40&stop=1)
- [Planar drone · Ranking vs Original · 190000](http://127.0.0.1:8770/live.html?body=raw_drone&model=r10-relative-regret&reference=r10-original&seed=190000&delay=0&stop=1)
- [Quadcopter, 40 ms delay · Ranking vs Default · 190095](http://127.0.0.1:8770/live.html?body=quad&model=r10-relative-regret&reference=candidate&seed=190095&delay=40&stop=1)
- [Cart and pole · Original vs Default · 190095](http://127.0.0.1:8770/live.html?body=cartpole&model=r10-original&reference=candidate&seed=190095&delay=0&stop=1)
- [Connected tanks, 40 ms delay · Ranking vs Original · 190095](http://127.0.0.1:8770/live.html?body=tanks&model=r10-relative-regret&reference=r10-original&seed=190095&delay=40&stop=1)

The [compressed records](data/installed.json.gz) hold one entry for each of the 288 start and preset combinations. In each entry the traces follow the body order first at ordinary timing and then at 40 ms delay, then center, ring and reversal in each family, then moving and center feedback on the moving target. The Ranking records use a [combined identifier](../../lab/continual/trust/scoring.py) for the shared predictor, rule name and learned weights. The individual file hashes follow.

- `control-ends-460.npz` · `2c4b62f070dc060c314459e4bfc5ac32ed30722b48f8fb8faf0abded390048fa`
- `original-1000.npz` · `2d6e84781d8261c109e778efa22c6ed8721c376ac46ce20eba5e3640e814f8b0`
- `relative-regret-1000.npz` · `2dc51aafdfd7195d0daf3b6c8ee8d4796650e31e0b6867c766b97a32b02211f9`
- Protocol through the paragraph above the measurement heading · `f9c5b9892ec54fbff842129e2e358259d8925c59a78b7d302466ec2ba85d5444`
- Compact JSON before compression · `f933a58edd4a6e4ede3043318087f4a0056f67e5a1a905fc4ae2f218514cb8f7`

From the repository root, verify the checked-in records, recompute every table and replay the viewer pairs using NumPy and the installed weights. This works offline without training data or a running server.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -m lab.continual.trust.installed --check --live
.venv/bin/python -m unittest lab.tests.test_trust_installed
```

To simulate every visit again and rebuild this report, run the following two commands with the same environment. Add `--resume` to the first command to reuse completed start and preset pairs after an interruption.

```sh
nice -n 10 .venv/bin/python -m lab.continual.trust.installed --run --jobs 4
.venv/bin/python -m lab.continual.trust.installed --publish
```
