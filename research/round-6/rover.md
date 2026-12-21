# Why did the rover take longer to reach the goal?

**The 80 ms controller spent more time with the goal off to the side.** During the approach, the biggest error was predicting how a command would change the next two observations compared with coasting. Once the rover got within 10 cm, the learned reward ranking also mattered.

This explains a pattern on the six [development fits](control-choice.md). The drop in ordinary rover reward did not repeat in the [separate confirmation](control.md). No confirmation visits were used here. The [diagnostic summaries](./data/rover-diagnosis.json) include results by fit.

## Where the time went

Each controller had 24 matched starts per condition. All reached the 10 cm region. We count the first command boundary at which the axle midpoint was inside it. The rover can reverse, so either end can lead. We call the goal sideways when it lies more than 60° from **both** driving directions.

| Motor delay | Controller | Visit reward | First arrival | Sideways before arrival | Other time before arrival |
| --- | --- | ---: | ---: | ---: | ---: |
| None | 80 ms | +0.4206 | 6.16 s | 3.60 s | 2.56 s |
| None | 100 ms | +0.4757 | 5.18 s | 2.17 s | 3.02 s |
| 40 ms | 80 ms | +0.3944 | 6.03 s | 3.05 s | 2.98 s |
| 40 ms | 100 ms | +0.3966 | 5.33 s | 2.13 s | 3.20 s |

Without extra delay, the candidate spent 1.43 s longer sideways and 0.46 s less in the other orientations. All six fit averages showed more sideways time. The difference remained positive at thresholds of 45° (+1.67 s) and 75° (+0.72 s). The gap varied across starts. Fit 342 alone contributed 3.25 s to the sum of the six arrival-time differences. With delay, the candidate made up most of its slower arrival with higher reward after arrival (+0.763 versus +0.716, pooled over post-arrival decisions).

## Which commands disappointed?

We finished each visit before testing alternatives. From a copy of every pre-command state, including wheel inertia and any pending command, we tried each proposal twice as assumed by the planner. We compared its mean reward with two zero commands from the same state. A zero command allows the wheels to coast. The live controller actually reconsidered after one command. The first reward of every chosen branch exactly reproduced that live step.

These rows cover ordinary decisions starting at least 10 cm away, including any excursions after arrival. “Worse” is the share of all such decisions whose chosen command earned less than zero commands. The last two columns repeat the measurement for the original controller on its own paths.

| Starting state | 80 ms decisions | 80 ms predicted gain | 80 ms actual gain | 80 ms worse | 100 ms actual gain | 100 ms worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sideways | 1,099 | +0.00459 | +0.00025 | 46.3% | +0.00084 | 44.3% |
| Within 60° of either end | 819 | +0.01170 | +0.02817 | 16.8% | +0.03333 | 23.4% |
| Moving toward goal | 1,071 | +0.01009 | +0.01662 | 26.2% | +0.02580 | 24.8% |
| Moving away | 434 | +0.00518 | +0.01218 | 35.5% | +0.02079 | 35.1% |
| Turning into alignment | 1,029 | +0.00631 | +0.01158 | 36.0% | +0.01858 | 34.2% |
| Turning out of alignment | 714 | +0.00815 | +0.00956 | 34.2% | +0.01564 | 32.6% |

Motion toward or away requires radial speed above 0.02 m/s. Turning measures the instantaneous change in absolute heading cosine from rotation alone with the current bearing held fixed, above +0.1 or below −0.1 per second. These slices overlap. Turning away by itself did not predict a higher loss rate than turning in.

Speed mattered. Below 0.05 m/s along the drive axis, the mean cosine between predicted and actual two-step command effects relative to zero was 0.43 for the candidate. At higher speeds it was 0.70. The original scored 0.31 and 0.57. Undefined directions are omitted. The controller observes two goal offsets and reward and remembers its commands. Tiny movements give little direct evidence about the hidden heading.

## Motion or reward?

Regret is the best measured two-command mean in the offered menu minus the mean for the chosen proposal. For each column we reranked the same menu offline, changing only the indicated forecasts. Smaller is better.

| Delay | State | Controller | Actual regret | Correct coast only | Correct command effect only | Correct all motion | Exact endpoint reward only | Correct both |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | Outside 10 cm | 80 ms | .01502 | .01452 | .00204 | .00121 | .01475 | .00008 |
| None | Outside 10 cm | 100 ms | .03727 | .03502 | .00305 | .00072 | .03662 | .00038 |
| 40 ms | Outside 10 cm | 80 ms | .00881 | .00858 | .00138 | .00065 | .00847 | .00003 |
| 40 ms | Outside 10 cm | 100 ms | .02958 | .02935 | .00201 | .00047 | .03031 | .00032 |
| None | Inside 10 cm | 80 ms | .04096 | .04155 | .03276 | .03417 | .02321 | .00112 |
| None | Inside 10 cm | 100 ms | .05851 | .05822 | .04248 | .03942 | .04137 | .00275 |
| 40 ms | Inside 10 cm | 80 ms | .02604 | .02533 | .02104 | .01733 | .01716 | .00067 |
| 40 ms | Inside 10 cm | 100 ms | .04217 | .04115 | .02696 | .01627 | .03489 | .00178 |

Each predicted endpoint is the predicted zero-command offset plus the predicted difference caused by the command. We replaced either term or both with the corresponding measured quantities, then applied the same learned readout with its original eight-outcome adjustment. The exact endpoint reward uses the simulator’s distance formula on predicted offsets. Correcting both uses that formula on measured offsets. A small gap remains because the actual reward averages every physics tick. The substitutions interact and their gains cannot be added.

Correcting command effects alone removed **86%** of the ordinary candidate’s outside regret, and **84%** with delay. It beat correcting the endpoint reward in all six fits under both conditions. Inside 10 cm the ordinary candidate benefited more from the reward substitution.

Near the goal, momentum also mattered. Holding the proposal twice and then commanding zero through 400 ms gave the ordinary candidate a gap of .1000. Even a perfect two-step choice would leave .0290 there. This continuation tests momentum with no further feedback. It does not estimate a live replanning policy.

## What this comparison can establish

The ordinary candidate’s sideways choices improved absolute heading cosine by .0625 versus coasting, measured against the initial bearing after two commands. The original improved it by .1604. Those comparisons cover different states and 160 versus 200 ms. Using the original weights on the candidate’s *same* observations, history, clock and proposals gave .0577. Restoring uniform proposals with the candidate’s own weights gave .0761. Neither substitution recovered the full difference. The first test puts the older weights on an unfamiliar clock. Both tests change a single choice and leave the actual path intact.

The candidate’s smaller native regret does not imply a better complete visit. The menu, time available to turn and the states visited differ. The current [branch training](rank-training.md) already emphasizes differences in reward. I would test an additional loss on differences in **sensor motion** between each proposed command and the zero branch at several physical times, including histories with little movement. Compare arrival and holding performance across bodies at a fixed proposal budget. No steering rule or privileged input was added here.

## Reproduce

Use the existing development checkpoints `ends-4-{340..345}.npz` and `clean-5-{340..345}.npz` under `lab/.cache/r6/latency-selection/`. The runner uses `latency_selection.seeds` (44000–44023), the two frozen recipes from `control_check` and the [saved selection outcomes](./data/control-selection.json). It verifies visit means, first quarters and last halves exactly. Every visit covers 20 s and 5,000 proposals. The 96 visits provide 21,600 decisions and 480,000 offered branches, plus one unscaled comparison branch per candidate decision. Decisions in a visit are dependent. All thresholds and comparisons here are exploratory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.rover_diagnosis --jobs 5
.venv/bin/python -m unittest lab.tests.test_rover_diagnosis
```
